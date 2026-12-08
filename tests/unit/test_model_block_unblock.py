from unittest.mock import AsyncMock, MagicMock

import pytest

import litellm
from litellm.proxy._types import (
    BlockModelRequest,
    LitellmUserRoles,
    ProxyException,
    ReconcileOutcome,
    UserAPIKeyAuth,
)
from litellm.types.router import RouterRateLimitError
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs


def _setup_model_block_mocks(monkeypatch, *, updated_blocked: bool):
    model_id = "model-123"

    existing_row = MagicMock()
    existing_row.model_dump.return_value = {
        "model_name": "gpt-4o",
        "litellm_params": {"model": "openai/gpt-4o"},
        "model_info": {"id": model_id},
    }

    updated_row = MagicMock()
    updated_row.model_id = model_id
    updated_row.blocked = updated_blocked

    model_table = MagicMock()
    model_table.find_unique = AsyncMock(return_value=existing_row)
    model_table.update = AsyncMock(return_value=updated_row)

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_proxymodeltable = model_table

    mock_router = route_entry_points_to_stubs(MagicMock())
    mock_router.get_model_ids.return_value = [model_id]

    # No reconcile ran in these tests, so both fields are None and the verdict falls
    # back to reading the router live -- which is what the get_model_ids side_effects
    # below drive.
    mock_clear_cache = AsyncMock(return_value=ReconcileOutcome(still_desired=None, live_after=None))
    mock_audit_log = AsyncMock(return_value=None)

    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", mock_prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.store_model_in_db", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", mock_router)
    monkeypatch.setattr("litellm.proxy.proxy_server.litellm_proxy_admin_name", "admin")
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.model_management_endpoints.clear_cache",
        mock_clear_cache,
    )
    monkeypatch.setattr(
        "litellm.proxy.management_endpoints.model_management_endpoints.create_object_audit_log",
        mock_audit_log,
    )

    return model_id, model_table, updated_row, mock_clear_cache, mock_audit_log


def _proxy_admin() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        user_id="admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
        api_key="sk-admin",
    )


@pytest.mark.asyncio
async def test_model_block_endpoint_sets_blocked_true(monkeypatch):
    from litellm.proxy.management_endpoints.model_management_endpoints import (
        block_model,
    )

    model_id, model_table, updated_row, mock_clear_cache, mock_audit_log = _setup_model_block_mocks(
        monkeypatch, updated_blocked=True
    )

    result = await block_model(
        data=BlockModelRequest(model_id=model_id),
        http_request=MagicMock(),
        user_api_key_dict=_proxy_admin(),
        litellm_changed_by="operator@example.com",
    )

    assert result == updated_row
    model_table.update.assert_awaited_once()
    update_kwargs = model_table.update.await_args.kwargs
    assert update_kwargs["where"] == {"model_id": model_id}
    assert update_kwargs["data"]["blocked"] is True
    assert update_kwargs["data"]["updated_by"] == "admin"
    assert "updated_at" in update_kwargs["data"]
    mock_clear_cache.assert_awaited_once_with()
    assert mock_audit_log.call_args.kwargs["action"] == "blocked"
    assert mock_audit_log.call_args.kwargs["litellm_changed_by"] == "operator@example.com"


@pytest.mark.asyncio
async def test_model_unblock_endpoint_sets_blocked_false(monkeypatch):
    from litellm.proxy.management_endpoints.model_management_endpoints import (
        unblock_model,
    )

    model_id, model_table, updated_row, mock_clear_cache, mock_audit_log = _setup_model_block_mocks(
        monkeypatch, updated_blocked=False
    )

    result = await unblock_model(
        data=BlockModelRequest(model_id=model_id),
        http_request=MagicMock(),
        user_api_key_dict=_proxy_admin(),
        litellm_changed_by=None,
    )

    assert result == updated_row
    model_table.update.assert_awaited_once()
    assert model_table.update.await_args.kwargs["data"]["blocked"] is False
    mock_clear_cache.assert_awaited_once_with()
    assert mock_audit_log.call_args.kwargs["action"] == "unblocked"


@pytest.mark.asyncio
async def test_model_block_endpoint_requires_proxy_admin(monkeypatch):
    from litellm.proxy.management_endpoints.model_management_endpoints import (
        block_model,
    )

    model_id, model_table, _, _, _ = _setup_model_block_mocks(monkeypatch, updated_blocked=True)
    non_admin = UserAPIKeyAuth(
        user_id="internal-user",
        user_role=LitellmUserRoles.INTERNAL_USER,
        api_key="sk-user",
    )

    with pytest.raises(ProxyException) as exc_info:
        await block_model(
            data=BlockModelRequest(model_id=model_id),
            http_request=MagicMock(),
            user_api_key_dict=non_admin,
            litellm_changed_by=None,
        )

    assert exc_info.value.code == "403"
    assert "Only proxy admins" in exc_info.value.message
    model_table.update.assert_not_awaited()


def test_router_returns_no_healthy_deployment_when_model_is_fully_blocked():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4o",
                "litellm_params": {"model": "openai/gpt-4o-0"},
                "model_info": {"id": "dep-0", "blocked": True},
            },
            {
                "model_name": "gpt-4o",
                "litellm_params": {"model": "openai/gpt-4o-1"},
                "model_info": {"id": "dep-1", "blocked": True},
            },
        ]
    )

    with pytest.raises(RouterRateLimitError) as exc_info:
        router.get_available_deployment(model="gpt-4o", request_kwargs={})

    assert "No deployments available for selected model" in str(exc_info.value)
    assert "Passed model=gpt-4o" in str(exc_info.value)


@pytest.mark.asyncio
async def test_route_request_returns_403_when_model_is_fully_blocked(monkeypatch):
    from litellm.proxy.route_llm_request import route_request

    router = litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4o",
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"id": "dep-0", "blocked": True},
            }
        ]
    )
    monkeypatch.setattr(
        "litellm.proxy.route_llm_request.add_shared_session_to_data",
        AsyncMock(return_value=None),
    )

    with pytest.raises(litellm.PermissionDeniedError) as exc_info:
        await route_request(
            data={"model": "gpt-4o", "data_source_config": {"type": "custom"}, "testing_criteria": []},
            llm_router=router,
            user_model=None,
            route_type="acreate_eval",
        )

    assert exc_info.value.status_code == 403
    assert "Model is blocked" in exc_info.value.message


def _wildcard_row(pattern: str, model_id: str, team_id: str | None, order: int | None, blocked: bool):
    return {
        "model_name": pattern if team_id is None else f"model_name_{team_id}_{model_id}",
        "litellm_params": {"model": "openai/*"},
        "model_info": {
            "id": model_id,
            "team_id": team_id,
            "team_public_model_name": None if team_id is None else pattern,
            "wildcard_order": order,
            "blocked": blocked,
        },
    }


async def _route_wildcard_request(monkeypatch, rows, team_id: str | None):
    from litellm.proxy.route_llm_request import route_request

    monkeypatch.setattr("litellm.proxy.route_llm_request.add_shared_session_to_data", AsyncMock(return_value=None))
    return await route_request(
        data={
            "model": "or/google/gemini",
            "data_source_config": {"type": "custom"},
            "testing_criteria": [],
            "metadata": {"user_api_key_team_id": team_id},
        },
        llm_router=litellm.Router(model_list=[_wildcard_row(*row) for row in rows]),
        user_model=None,
        route_type="acreate_eval",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param((("or/google/*", "shared", None, 1, True),), id="the-only-route"),
        pytest.param(
            (("or/google/*", "shared", None, 1, True), ("or/*", "team", "team-a", 5, False)),
            id="chosen-over-the-team-route-by-its-wildcard-order",
        ),
        pytest.param(
            (
                ("or/google/*", "shared", None, 1, True),
                ("or/*", "team", "team-a", 5, False),
                ("or/*", "unordered", "team-a", None, False),
            ),
            id="chosen-over-a-team-route-with-an-unordered-member",
        ),
    ],
)
async def test_route_request_returns_403_for_a_team_on_a_paused_proxy_wide_wildcard_route(monkeypatch, rows):
    with pytest.raises(litellm.PermissionDeniedError) as exc_info:
        await _route_wildcard_request(monkeypatch, rows, "team-a")

    assert (exc_info.value.status_code, "Model is blocked" in exc_info.value.message) == (403, True)


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            (("or/google/*", "shared", None, None, True), ("or/*", "team", "team-a", None, False)),
            id="no-order-anywhere",
        ),
        pytest.param(
            (("or/google/*", "shared", None, 1, True), ("or/*", "team", "team-a", 1, False)),
            id="a-tied-order",
        ),
        pytest.param(
            (("or/google/*", "shared", None, 5, True), ("or/*", "team", "team-a", 1, False)),
            id="the-team-route-ordered-ahead",
        ),
        pytest.param(
            (("or/google/*", "shared", None, 1, False), ("or/*", "team", "team-a", 5, True)),
            id="a-paused-team-route-behind-an-active-proxy-wide-one",
        ),
        pytest.param(
            (("or/google/*", "shared", None, None, False), ("or/*", "team", "team-a", None, True)),
            id="a-paused-team-route-with-no-order-anywhere",
        ),
    ],
)
def test_route_request_does_not_refuse_a_team_whose_wildcard_route_is_not_a_paused_proxy_wide_winner(rows):
    from litellm.proxy.route_llm_request import _raise_if_model_fully_blocked

    router = litellm.Router(model_list=[_wildcard_row(*row) for row in rows])

    refused = _raise_if_model_fully_blocked(
        llm_router=router, data={"model": "or/google/gemini"}, route_type="acreate_eval", team_id="team-a"
    )

    assert refused is None


def _endpoint_bound_rows(shared_endpoint: str):
    shared = _wildcard_row("or/google/*", "shared", None, 1, True)
    shared["model_info"].update({"enforce_supported_endpoints": True, "supported_endpoints": [shared_endpoint]})
    return [shared, _wildcard_row("or/*", "team", "team-a", 5, False)]


async def _route_team_chat(monkeypatch, model_list):
    from litellm.proxy.route_llm_request import route_request

    monkeypatch.setattr("litellm.proxy.route_llm_request.add_shared_session_to_data", AsyncMock(return_value=None))
    return await route_request(
        data={
            "model": "or/google/gemini",
            "messages": [{"role": "user", "content": "hi"}],
            "mock_response": "served",
            "metadata": {"user_api_key_team_id": "team-a"},
        },
        llm_router=litellm.Router(model_list=model_list),
        user_model=None,
        route_type="acompletion",
    )


@pytest.mark.asyncio
async def test_route_request_serves_a_team_chat_call_when_the_paused_lower_ordered_wildcard_refuses_chat(monkeypatch):
    response = await (await _route_team_chat(monkeypatch, _endpoint_bound_rows("/v1/embeddings")))

    assert (response.choices[0].message.content, response._hidden_params["model_id"]) == ("served", "team")


@pytest.mark.asyncio
async def test_route_request_returns_403_for_a_team_chat_call_on_a_paused_lower_ordered_wildcard_serving_chat(
    monkeypatch,
):
    with pytest.raises(litellm.PermissionDeniedError) as exc_info:
        await _route_team_chat(monkeypatch, _endpoint_bound_rows("/v1/chat/completions"))

    assert (exc_info.value.status_code, "Model is blocked" in exc_info.value.message) == (403, True)


def _serving_only(row, endpoint: str):
    bound = {"enforce_supported_endpoints": True, "supported_endpoints": [endpoint]}
    return {**row, "model_info": {**row["model_info"], **bound}}


def _team_routes_split_by_endpoint(shared_blocked: bool):
    return [
        _wildcard_row("or/google/*", "shared", None, 2, shared_blocked),
        _serving_only(_wildcard_row("or/*", "team-embeddings", "team-a", 1, False), "/v1/embeddings"),
        _wildcard_row("or/*", "team-chat", "team-a", 3, False),
    ]


@pytest.mark.asyncio
async def test_route_request_serves_a_team_chat_call_from_the_wildcard_ordered_ahead_of_its_chat_route(monkeypatch):
    response = await (await _route_team_chat(monkeypatch, _team_routes_split_by_endpoint(shared_blocked=False)))

    assert (response.choices[0].message.content, response._hidden_params["model_id"]) == ("served", "shared")


@pytest.mark.asyncio
async def test_route_request_returns_403_for_a_team_chat_call_on_a_paused_wildcard_ordered_ahead_of_its_chat_route(
    monkeypatch,
):
    with pytest.raises(litellm.PermissionDeniedError) as exc_info:
        await _route_team_chat(monkeypatch, _team_routes_split_by_endpoint(shared_blocked=True))

    assert (exc_info.value.status_code, "Model is blocked" in exc_info.value.message) == (403, True)


@pytest.mark.parametrize("team_id", ["team-a", None])
def test_route_request_reads_a_paused_wildcard_beside_an_active_sibling_the_same_for_a_team_it_outranks(team_id):
    from litellm.proxy.route_llm_request import _raise_if_model_fully_blocked

    router = litellm.Router(
        model_list=[
            _serving_only(_wildcard_row("or/google/*", "shared-chat", None, 1, True), "/v1/chat/completions"),
            _serving_only(_wildcard_row("or/google/*", "shared-embeddings", None, 2, False), "/v1/embeddings"),
            _wildcard_row("or/*", "team", "team-a", 9, False),
        ]
    )

    refused = _raise_if_model_fully_blocked(
        llm_router=router,
        data={"model": "or/google/gemini", "messages": [{"role": "user", "content": "hi"}]},
        route_type="acompletion",
        team_id=team_id,
    )

    assert refused is None


@pytest.mark.asyncio
async def test_model_block_surfaces_wholesale_reload_failure(monkeypatch):
    """The write endpoints owe the caller an error when the pod failed to reload at all;
    the DB row is saved but this pod is not serving the change."""
    from litellm.proxy._types import ProxyException
    from litellm.proxy.management_endpoints.model_management_endpoints import block_model

    model_id, model_table, updated_row, mock_clear_cache, mock_audit_log = _setup_model_block_mocks(
        monkeypatch, updated_blocked=True
    )
    wiped_router = MagicMock()
    wiped_router.get_model_ids.side_effect = [[model_id], []]
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", wiped_router)

    with pytest.raises(ProxyException, match=model_id):
        await block_model(
            data=BlockModelRequest(model_id=model_id),
            http_request=MagicMock(),
            user_api_key_dict=_proxy_admin(),
            litellm_changed_by="operator@example.com",
        )

    assert mock_audit_log.call_args.kwargs["object_id"] == model_id


@pytest.mark.asyncio
async def test_model_block_surfaces_model_dropped_by_reload(monkeypatch):
    """A reload that completes but drops the written model (ignore_invalid_deployments
    swallowed its re-add) must not produce an unqualified success."""
    from litellm.proxy._types import ProxyException
    from litellm.proxy.management_endpoints.model_management_endpoints import block_model

    model_id, model_table, updated_row, mock_clear_cache, _ = _setup_model_block_mocks(
        monkeypatch, updated_blocked=True
    )
    dropped_router = MagicMock()
    dropped_router.get_model_ids.return_value = []
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", dropped_router)

    with pytest.raises(ProxyException, match=model_id):
        await block_model(
            data=BlockModelRequest(model_id=model_id),
            http_request=MagicMock(),
            user_api_key_dict=_proxy_admin(),
            litellm_changed_by="operator@example.com",
        )
