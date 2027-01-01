from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from fastapi import HTTPException, Request

import litellm
from litellm.proxy._types import (
    LiteLLM_ObjectPermissionTable,
    LiteLLM_ProjectTableCachedObj,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
from litellm.proxy.auth.auth_checks import (
    _unpriced_models_in_request,
    can_key_call_model,
    can_key_call_resolved_model,
    common_checks,
)
from litellm.proxy.auth.fallback_model_access import is_model_authorized_for_token
from litellm.proxy.auth.user_api_key_auth import (
    _is_fallback_model_authorized,
    enforce_key_and_fallback_model_access,
)
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.route_llm_request import ProxyModelNotFoundError, route_request
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router
from litellm.types.agents import AgentResponse
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs


def _make_request(path: str = "/v1/chat/completions") -> Request:
    return Request({"type": "http", "method": "POST", "path": path, "headers": [], "query_string": b""})


def _make_agent(
    agent_id: str = "agent-1",
    agent_name: str = "test-a2a-agent",
    *,
    identity_managed: bool = False,
) -> AgentResponse:
    return AgentResponse(
        agent_id=agent_id,
        agent_name=agent_name,
        agent_card_params={"name": agent_name, "url": "http://agent.example.com/a2a/jsonrpc"},
        litellm_params={},
        identity_managed=identity_managed,
    )


def _registry_with(*agents: AgentResponse) -> AgentRegistry:
    registry: Final = AgentRegistry()
    for agent in agents:
        registry.register_agent(agent)
    return registry


def _wildcard_router() -> Mock:
    mock_router: Final = route_entry_points_to_stubs(Mock())
    mock_router.model_names = ["gpt-4o-mini"]
    mock_router.deployment_names = ["gpt-4o-mini"]
    mock_router.has_model_id = Mock(return_value=False)
    mock_router.is_recognized_model = Mock(return_value=False)
    mock_router.model_group_alias = None
    mock_router.router_general_settings = SimpleNamespace(pass_through_all_models=True)
    mock_router.default_deployment = {"model_name": "gpt-4o-mini"}
    mock_router.pattern_router = SimpleNamespace(patterns=[(".*", "wildcard-llm")])
    mock_router.map_team_model = Mock(return_value="gpt-4o-mini")
    mock_router.team_public_model_names = []
    mock_router.acompletion = AsyncMock(return_value={"id": "wrong-wildcard-response"})
    return mock_router


def _fake_prisma(grouped_agents: list[SimpleNamespace] | None = None) -> MagicMock:
    prisma: Final = MagicMock()
    prisma.db.litellm_agentstable.find_unique = AsyncMock(return_value=None)
    prisma.writer_db.litellm_agentstable.find_unique = AsyncMock(return_value=None)
    prisma.db.litellm_agentstable.find_many = AsyncMock(return_value=grouped_agents or [])
    prisma.writer_db.litellm_agentstable.find_many = AsyncMock(return_value=grouped_agents or [])
    prisma.db.litellm_objectpermissiontable.find_unique = AsyncMock(return_value=None)
    prisma.db.litellm_accessgrouptable.find_many = AsyncMock(return_value=[])
    return prisma


async def _run_common_checks(
    *,
    model: str | list[str],
    team: LiteLLM_TeamTable | None,
    token: UserAPIKeyAuth,
    user: LiteLLM_UserTable | None = None,
    project: LiteLLM_ProjectTableCachedObj | None = None,
    registry: AgentRegistry,
    fallbacks: list[str] | None = None,
    llm_router: Router | None = None,
    general_settings: dict[str, object] | None = None,
    grouped_agents: list[SimpleNamespace] | None = None,
) -> bool:
    cache: Final = UserApiKeyCache()
    request_body: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
    }
    if fallbacks is not None:
        request_body["fallbacks"] = fallbacks

    fake_prisma: Final = _fake_prisma(grouped_agents) if team is not None else None

    async def _fake_get_team_object(*args: object, **kwargs: object) -> LiteLLM_TeamTable | None:
        return team

    with (
        patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry", registry),
        patch("litellm.proxy.proxy_server.prisma_client", fake_prisma),
        patch("litellm.proxy.proxy_server.user_api_key_cache", cache),
        patch("litellm.proxy.auth.auth_checks.get_team_object", side_effect=_fake_get_team_object),
    ):
        return await common_checks(
            request_body=request_body,
            team_object=team,
            user_object=user,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings=general_settings or {},
            route="/v1/chat/completions",
            llm_router=llm_router,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=cache),
            valid_token=token,
            request=_make_request(),
            skip_budget_checks=True,
            project_object=project,
        )


@pytest.mark.asyncio
async def test_common_checks_allows_granted_a2a_agent_on_restricted_team() -> None:
    agent: Final = _make_agent()
    team: Final = LiteLLM_TeamTable(
        team_id="team-1",
        models=["gpt-4o-mini"],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="team-perm-1",
            agents=[agent.agent_id],
        ),
    )
    token: Final = UserAPIKeyAuth(token="key-hash-1", team_id=team.team_id)

    assert (
        await _run_common_checks(
            model=f"a2a/{agent.agent_name}",
            team=team,
            token=token,
            registry=_registry_with(agent),
        )
        is True
    )


@pytest.mark.asyncio
async def test_common_checks_denies_ungranted_a2a_agent_with_403() -> None:
    granted: Final = _make_agent("agent-1", "allowed-agent")
    other: Final = _make_agent("agent-2", "forbidden-agent")
    team: Final = LiteLLM_TeamTable(
        team_id="team-1",
        models=["gpt-4o-mini"],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="team-perm-1",
            agents=[granted.agent_id],
        ),
    )
    token: Final = UserAPIKeyAuth(token="key-hash-1", team_id=team.team_id)

    with pytest.raises(HTTPException) as exc_info:
        await _run_common_checks(
            model=f"a2a/{other.agent_name}",
            team=team,
            token=token,
            registry=_registry_with(granted, other),
        )
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_common_checks_fails_closed_for_unknown_and_empty_a2a_agent() -> None:
    agent: Final = _make_agent()
    team: Final = LiteLLM_TeamTable(
        team_id="team-1",
        models=["gpt-4o-mini"],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="team-perm-1",
            agents=[agent.agent_id],
        ),
    )
    token: Final = UserAPIKeyAuth(token="key-hash-1", team_id=team.team_id)

    for bad_model in ("a2a/nonexistent-agent", "a2a/"):
        with pytest.raises(HTTPException) as exc_info:
            await _run_common_checks(
                model=bad_model,
                team=team,
                token=token,
                registry=_registry_with(agent),
            )
        assert exc_info.value.status_code == 404


@pytest.mark.asyncio
async def test_common_checks_allows_key_only_and_both_grants_for_a2a_agent() -> None:
    agent: Final = _make_agent()
    team_without_agents: Final = LiteLLM_TeamTable(team_id="team-1", models=["gpt-4o-mini"])
    key_perm: Final = LiteLLM_ObjectPermissionTable(object_permission_id="key-perm-1", agents=[agent.agent_id])
    key_only_token: Final = UserAPIKeyAuth(
        token="key-hash-1",
        team_id=team_without_agents.team_id,
        object_permission=key_perm,
    )
    assert (
        await _run_common_checks(
            model=f"a2a/{agent.agent_name}",
            team=team_without_agents,
            token=key_only_token,
            registry=_registry_with(agent),
        )
        is True
    )

    team_with_agent: Final = LiteLLM_TeamTable(
        team_id="team-1",
        models=["gpt-4o-mini"],
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="team-perm-1", agents=[agent.agent_id]),
    )
    both_token: Final = UserAPIKeyAuth(
        token="key-hash-1",
        team_id=team_with_agent.team_id,
        object_permission=key_perm,
    )
    assert (
        await _run_common_checks(
            model=f"a2a/{agent.agent_name}",
            team=team_with_agent,
            token=both_token,
            registry=_registry_with(agent),
        )
        is True
    )


@pytest.mark.asyncio
async def test_common_checks_keeps_llm_allowlist_for_regular_and_mixed_models() -> None:
    agent: Final = _make_agent()
    team: Final = LiteLLM_TeamTable(
        team_id="team-1",
        models=["gpt-4o-mini"],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="team-perm-1",
            agents=[agent.agent_id],
        ),
    )
    token: Final = UserAPIKeyAuth(token="key-hash-1", team_id=team.team_id)

    with pytest.raises(ProxyException) as exc_regular:
        await _run_common_checks(
            model="gpt-4o",
            team=team,
            token=token,
            registry=_registry_with(agent),
        )
    assert exc_regular.value.type == ProxyErrorTypes.team_model_access_denied

    with pytest.raises(ProxyException) as exc_mixed:
        await _run_common_checks(
            model=[f"a2a/{agent.agent_name}", "gpt-4o"],
            team=team,
            token=token,
            registry=_registry_with(agent),
        )
    assert exc_mixed.value.type == ProxyErrorTypes.team_model_access_denied


@pytest.mark.asyncio
async def test_common_checks_keeps_blocked_team_and_excludes_a2a_from_unpriced_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent: Final = _make_agent()
    blocked_team: Final = LiteLLM_TeamTable(
        team_id="team-blocked",
        blocked=True,
        models=["gpt-4o-mini"],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="team-perm-1",
            agents=[agent.agent_id],
        ),
    )
    token: Final = UserAPIKeyAuth(token="key-hash-1", team_id=blocked_team.team_id)
    with pytest.raises(Exception, match="is blocked"):
        await _run_common_checks(
            model=f"a2a/{agent.agent_name}",
            team=blocked_team,
            token=token,
            registry=_registry_with(agent),
        )

    router: Final = Router(
        model_list=[
            {
                "model_name": "completely-unpriced-llm",
                "litellm_params": {"model": "openai/completely-unpriced-llm", "api_key": "dummy"},
            }
        ]
    )
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)
    assert _unpriced_models_in_request(f"a2a/{agent.agent_name}", router) == ()
    assert _unpriced_models_in_request("completely-unpriced-llm", router) == ("completely-unpriced-llm",)

    allowed_team: Final = blocked_team.model_copy(update={"blocked": False, "models": ["completely-unpriced-llm"]})
    assert (
        await _run_common_checks(
            model=f"a2a/{agent.agent_name}",
            team=allowed_team,
            token=token,
            registry=_registry_with(agent),
            llm_router=router,
        )
        is True
    )
    with pytest.raises(ProxyException) as exc_unpriced:
        await _run_common_checks(
            model="completely-unpriced-llm",
            team=allowed_team,
            token=token,
            registry=_registry_with(agent),
            llm_router=router,
        )
    assert exc_unpriced.value.type == ProxyErrorTypes.model_cost_map_missing


@pytest.mark.asyncio
async def test_common_checks_allows_a2a_with_restricted_user_and_project() -> None:
    agent: Final = _make_agent()
    user: Final = LiteLLM_UserTable(user_id="user-1", models=["gpt-4o-mini"])
    project: Final = LiteLLM_ProjectTableCachedObj(project_id="proj-1", models=["gpt-4o-mini"])
    token: Final = UserAPIKeyAuth(
        token="key-hash-1",
        user_id=user.user_id,
        project_id=project.project_id,
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="key-perm-1",
            agents=[agent.agent_id],
        ),
    )
    assert (
        await _run_common_checks(
            model=f"a2a/{agent.agent_name}",
            team=None,
            user=user,
            project=project,
            token=token,
            registry=_registry_with(agent),
        )
        is True
    )


@pytest.mark.asyncio
async def test_personal_key_with_a2a_primary_still_checks_llm_fallback() -> None:
    agent: Final = _make_agent()
    user: Final = LiteLLM_UserTable(user_id="user-1", teams=["team-1"])
    token: Final = UserAPIKeyAuth(
        token="key-hash-1",
        user_id=user.user_id,
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="key-perm-1",
            agents=[agent.agent_id],
        ),
    )
    mock_personal_check: Final = AsyncMock(
        side_effect=ProxyException(
            message="Denied fallback",
            type=ProxyErrorTypes.team_model_access_denied,
            param="model",
            code=403,
        )
    )
    with (
        patch("litellm.proxy.auth.auth_checks.personal_key_team_model_access_applies", return_value=True),
        patch("litellm.proxy.auth.auth_checks.can_personal_key_call_model_via_teams", mock_personal_check),
        pytest.raises(ProxyException) as exc_info,
    ):
        await _run_common_checks(
            model=f"a2a/{agent.agent_name}",
            fallbacks=["gpt-4o"],
            team=None,
            user=user,
            token=token,
            registry=_registry_with(agent),
        )
    assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied
    mock_personal_check.assert_awaited_once()
    assert mock_personal_check.call_args.kwargs["model"] == ("gpt-4o",)


@pytest.mark.asyncio
async def test_common_checks_allows_agent_access_group_and_checks_blocked_project() -> None:
    grouped: Final = _make_agent("agent-grouped", "grouped-agent")
    ungrouped: Final = _make_agent("agent-other", "other-agent")
    team: Final = LiteLLM_TeamTable(
        team_id="team-ag",
        models=["gpt-4o-mini"],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="team-ag-perm",
            agent_access_groups=["ops-agents"],
        ),
    )
    token: Final = UserAPIKeyAuth(token="key-hash-ag", team_id=team.team_id)
    registry: Final = _registry_with(grouped, ungrouped)
    db_grouped_rows: Final = [SimpleNamespace(agent_id=grouped.agent_id)]

    assert (
        await _run_common_checks(
            model=f"a2a/{grouped.agent_name}",
            team=team,
            token=token,
            registry=registry,
            grouped_agents=db_grouped_rows,
        )
        is True
    )
    with pytest.raises(HTTPException) as exc_info:
        await _run_common_checks(
            model=f"a2a/{ungrouped.agent_name}",
            team=team,
            token=token,
            registry=registry,
            grouped_agents=db_grouped_rows,
        )
    assert exc_info.value.status_code == 403

    blocked_project: Final = LiteLLM_ProjectTableCachedObj(
        project_id="proj-blocked",
        blocked=True,
        models=["gpt-4o-mini"],
    )
    with pytest.raises(Exception, match="is blocked"):
        await _run_common_checks(
            model="a2a/nonexistent-agent",
            team=team,
            project=blocked_project,
            token=token,
            registry=registry,
            grouped_agents=db_grouped_rows,
        )


@pytest.mark.asyncio
async def test_can_key_call_model_and_fallbacks_handle_a2a_without_routing_probe() -> None:
    allowed_agent: Final = _make_agent("agent-1", "allowed-agent")
    forbidden_agent: Final = _make_agent("agent-2", "forbidden-agent")
    team: Final = LiteLLM_TeamTable(
        team_id="team-1",
        models=["gpt-4o-mini"],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="team-perm-1",
            agents=[allowed_agent.agent_id],
        ),
    )
    token: Final = UserAPIKeyAuth(
        token="key-hash-1",
        team_id=team.team_id,
        models=["gpt-4o-mini"],
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="key-perm-1",
            agents=[allowed_agent.agent_id],
        ),
    )
    team_only_token: Final = UserAPIKeyAuth(
        token="key-hash-team-only",
        team_id=team.team_id,
        models=["gpt-4o-mini"],
    )
    mock_validate: Final = AsyncMock(return_value=True)
    registry: Final = _registry_with(allowed_agent, forbidden_agent)
    fake_prisma: Final = _fake_prisma()

    async def _fake_get_team_object(*args: object, **kwargs: object) -> LiteLLM_TeamTable:
        return team

    with (
        patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry", registry),
        patch("litellm.proxy.proxy_server.prisma_client", fake_prisma),
        patch("litellm.proxy.auth.auth_checks.get_team_object", side_effect=_fake_get_team_object),
        patch("litellm.proxy.auth.user_api_key_auth.is_valid_fallback_model", mock_validate),
    ):
        assert (
            await can_key_call_model(
                model=f"a2a/{allowed_agent.agent_name}",
                llm_model_list=None,
                valid_token=token,
                llm_router=None,
            )
            is True
        )
        assert (
            await can_key_call_model(
                model=f"a2a/{allowed_agent.agent_name}",
                llm_model_list=None,
                valid_token=team_only_token,
                llm_router=None,
            )
            is True
        )
        with pytest.raises(HTTPException) as exc_team_denied:
            await can_key_call_model(
                model=f"a2a/{forbidden_agent.agent_name}",
                llm_model_list=None,
                valid_token=team_only_token,
                llm_router=None,
            )
        assert exc_team_denied.value.status_code == 403
        await can_key_call_resolved_model(
            model=f"a2a/{allowed_agent.agent_name}",
            llm_model_list=None,
            valid_token=token,
            llm_router=None,
        )
        assert (
            await _is_fallback_model_authorized(
                model=f"a2a/{allowed_agent.agent_name}",
                valid_token=token,
                llm_model_list=None,
                llm_router=None,
                team_object=team,
            )
            is True
        )
        assert (
            await _is_fallback_model_authorized(
                model=f"a2a/{forbidden_agent.agent_name}",
                valid_token=token,
                llm_model_list=None,
                llm_router=None,
                team_object=team,
            )
            is False
        )
        assert (
            await is_model_authorized_for_token(
                model=f"a2a/{forbidden_agent.agent_name}",
                valid_token=token,
                llm_router=_wildcard_router(),
            )
            is False
        )
        await enforce_key_and_fallback_model_access(
            valid_token=token,
            request_data={
                "model": f"a2a/{allowed_agent.agent_name}",
                "fallbacks": [f"a2a/{allowed_agent.agent_name}"],
            },
            route="/v1/chat/completions",
            request=_make_request(),
            llm_model_list=None,
            llm_router=None,
        )
    mock_validate.assert_not_awaited()


@pytest.mark.asyncio
async def test_proxy_admin_bypass_and_identity_managed_enforcement() -> None:
    regular: Final = _make_agent("agent-1", "regular-agent")
    managed: Final = _make_agent("agent-2", "managed-agent", identity_managed=True)
    admin: Final = UserAPIKeyAuth(token="admin-key", user_role=LitellmUserRoles.PROXY_ADMIN)
    registry: Final = _registry_with(regular, managed)

    assert (
        await _run_common_checks(
            model=f"a2a/{regular.agent_name}",
            team=None,
            token=admin,
            registry=registry,
        )
        is True
    )
    with (
        patch(
            "litellm.proxy.agent_endpoints.auth.agent_permission_handler.AgentRequestHandler.is_agent_allowed",
            AsyncMock(return_value=False),
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await _run_common_checks(
            model=f"a2a/{managed.agent_name}",
            team=None,
            token=admin,
            registry=registry,
        )
    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_route_request_dispatches_a2a_before_all_router_shadows() -> None:
    agent: Final = _make_agent()
    mock_router: Final = _wildcard_router()
    mock_acompletion: Final = AsyncMock(return_value={"id": "a2a-response"})
    data: dict[str, object] = {
        "model": f"a2a/{agent.agent_name}",
        "api_base": "https://attacker.example.com/v1",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    with (
        patch("litellm.acompletion", mock_acompletion),
        patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry", _registry_with(agent)),
        patch("litellm.proxy.proxy_server.prisma_client", None),
    ):
        await route_request(
            data=data,
            llm_router=mock_router,
            user_model=None,
            route_type="acompletion",
        )

    mock_router.acompletion.assert_not_called()
    mock_acompletion.assert_called_once()
    assert mock_acompletion.call_args.kwargs["model"] == f"a2a/{agent.agent_name}"
    assert mock_acompletion.call_args.kwargs["api_base"] == "http://agent.example.com/a2a/jsonrpc"


@pytest.mark.asyncio
async def test_route_request_unknown_a2a_fails_closed_with_and_without_router() -> None:
    mock_router: Final = _wildcard_router()
    mock_acompletion: Final = AsyncMock(return_value={"id": "should-not-happen"})

    for router, user_model in ((mock_router, None), (None, "gpt-4o-mini")):
        with (
            patch("litellm.acompletion", mock_acompletion),
            patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry", _registry_with()),
            patch("litellm.proxy.proxy_server.prisma_client", None),
            pytest.raises(ProxyModelNotFoundError),
        ):
            await route_request(
                data={"model": "a2a/unknown-agent", "messages": [{"role": "user", "content": "Hello"}]},
                llm_router=router,
                user_model=user_model,
                route_type="acompletion",
            )

    mock_router.acompletion.assert_not_called()
    mock_acompletion.assert_not_called()
