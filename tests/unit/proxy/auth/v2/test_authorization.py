import asyncio
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final

import pytest
from pydantic import JsonValue

from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import hash_token
from litellm.proxy.auth.v2.authentication import Authenticated, authenticate
from litellm.proxy.auth.v2.authorization import (
    Allowed,
    Denied,
    Inference,
    ModelsRead,
    Operation,
    Unsupported,
    UsageRead,
    authorize,
    operation_for,
)
from litellm.proxy.auth.v2.token import mint
from litellm.repositories.personal_access_token_repository import PersonalAccessTokenRow

NOW: Final = datetime(2026, 6, 1, tzinfo=timezone.utc)
ALL_ACTIONS: Final = ("inference.invoke", "models.read", "usage.read")


def _grants(user_id: str, *actions: str) -> JsonValue:
    return [{"action": action, "target": {"user_id": user_id}} for action in actions]


def _authenticated(grants: JsonValue) -> Authenticated:
    secret: Final = mint()
    row: Final = PersonalAccessTokenRow(
        token_id="token-1",
        token_hash=hash_token(secret),
        name="laptop",
        user_id="owner",
        owner_created_at=None,
        grants=grants,
        expires_at=None,
        created_at=NOW,
    )

    async def tokens(token_hash: str) -> PersonalAccessTokenRow | None:
        return row if token_hash == row.token_hash else None

    async def owners(user_id: str) -> LiteLLM_UserTable | None:
        return LiteLLM_UserTable(user_id=user_id)

    outcome: Final = asyncio.run(authenticate(secret, tokens=tokens, owners=owners, now=NOW))
    assert isinstance(outcome, Authenticated)
    return outcome


@pytest.mark.parametrize(
    "route",
    [
        "/chat/completions",
        "/v1/chat/completions",
        "/engines/gpt-6/chat/completions",
        "/openai/deployments/gpt-6/chat/completions",
        "/completions",
        "/v1/completions",
        "/engines/gpt-6/completions",
        "/openai/deployments/gpt-6/completions",
        "/embeddings",
        "/v1/embeddings",
        "/engines/embedder/embeddings",
        "/openai/deployments/embedder/embeddings",
        "/responses",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
    ],
)
@pytest.mark.parametrize("gateway_mcp_tools", [False, True])
def test_a_post_to_an_inference_route_is_inference(route: str, gateway_mcp_tools: bool) -> None:
    assert operation_for("POST", route, {}, gateway_mcp_tools=gateway_mcp_tools) == Inference(
        gateway_mcp_tools=gateway_mcp_tools
    )


@pytest.mark.parametrize("route", ["/models", "/v1/models", "/models/gpt-6", "/v1/models/gpt-6"])
def test_a_get_of_the_model_list_or_one_model_is_a_models_read(route: str) -> None:
    assert operation_for("GET", route, {}, gateway_mcp_tools=False) == ModelsRead()


@pytest.mark.parametrize(
    ("query", "user_id"),
    [({}, None), ({"user_id": "somebody"}, "somebody"), ({"user_id": ""}, ""), ({"start_date": "2026-01-01"}, None)],
    ids=["no_user", "a_user", "a_blank_user", "other_params"],
)
def test_a_get_of_daily_activity_is_a_usage_read_of_the_user_the_query_names(
    query: Mapping[str, str], user_id: str | None
) -> None:
    assert operation_for("GET", "/user/daily/activity", query, gateway_mcp_tools=False) == UsageRead(user_id=user_id)


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("GET", "/v1/chat/completions"),
        ("GET", "/v1/responses"),
        ("GET", "/v1/responses/resp_1"),
        ("DELETE", "/v1/responses/resp_1"),
        ("POST", "/v1/responses/input_tokens"),
        ("POST", "/v1/responses/resp_1/cancel"),
        ("POST", "/openai/v1/responses"),
        ("POST", "/engines/gpt-6/responses"),
        ("POST", "/v1/chat/completions/extra"),
        ("POST", "/v1/messages/batches"),
        ("POST", "/anthropic/v1/messages"),
        ("POST", "/claude_code_gateway/v1/messages"),
        ("POST", "/v1/models"),
        ("DELETE", "/v1/models/gpt-6"),
        ("GET", "/v1/models/gpt-6/extra"),
        ("GET", "/claude_code_gateway/v1/models"),
        ("POST", "/user/daily/activity"),
        ("GET", "/user/daily/activity/aggregated"),
        ("GET", "/user/info"),
        ("GET", "/user/list"),
        ("GET", "/key/info"),
        ("POST", "/key/generate"),
        ("GET", "/model/info"),
        ("GET", "/spend/logs"),
        ("POST", "/mcp"),
        ("GET", "/mcp-rest/tools/list"),
        ("GET", "/v1/realtime"),
        ("POST", "/v1/images/generations"),
        ("POST", "/v1/files"),
        ("POST", "/management/v1/personal_access_tokens"),
        ("GET", "/management/v1/personal_access_tokens"),
        ("DELETE", "/management/v1/personal_access_tokens/token-1"),
        ("PUT", "/v1/chat/completions"),
        ("PATCH", "/v1/models"),
        ("HEAD", "/v1/models"),
        ("OPTIONS", "/v1/chat/completions"),
        ("post", "/v1/chat/completions"),
    ],
)
def test_every_other_method_and_route_is_unsupported(method: str, route: str) -> None:
    assert operation_for(method, route, {}, gateway_mcp_tools=False) == Unsupported(method=method, route=route)


@pytest.mark.parametrize(
    ("operation", "action"),
    [
        (Inference(gateway_mcp_tools=False), "inference.invoke"),
        (ModelsRead(), "models.read"),
        (UsageRead(user_id=None), "usage.read"),
    ],
    ids=["inference", "models_read", "usage_read"],
)
def test_an_operation_needs_exactly_its_own_grant(operation: Operation, action: str) -> None:
    others: Final = tuple(other for other in ALL_ACTIONS if other != action)
    assert authorize(_authenticated(_grants("owner", action)), operation) == Allowed()
    assert authorize(_authenticated(_grants("owner", *others)), operation) == Denied(
        reason=f"This personal access token is not granted {action}"
    )


def test_a_grant_on_another_user_grants_the_owner_nothing() -> None:
    borrowed: Final = _authenticated(_grants("somebody", *ALL_ACTIONS))
    assert authorize(borrowed, Inference(gateway_mcp_tools=False)) == Denied(
        reason="This personal access token is not granted inference.invoke"
    )
    assert authorize(borrowed, ModelsRead()) == Denied(reason="This personal access token is not granted models.read")
    assert authorize(borrowed, UsageRead(user_id=None)) == Denied(
        reason="This personal access token is not granted usage.read"
    )


@pytest.mark.parametrize("user_id", ["somebody", "", "OWNER"], ids=["another_user", "blank", "other_case"])
def test_usage_of_a_user_who_is_not_the_owner_is_denied(user_id: str) -> None:
    assert authorize(_authenticated(_grants("owner", *ALL_ACTIONS)), UsageRead(user_id=user_id)) == Denied(
        reason=f"This personal access token is not granted usage.read for user {user_id}"
    )


def test_usage_of_the_owner_named_in_the_query_is_allowed() -> None:
    assert authorize(_authenticated(_grants("owner", "usage.read")), UsageRead(user_id="owner")) == Allowed()


def test_an_unsupported_route_is_denied_whatever_the_token_is_granted() -> None:
    assert authorize(
        _authenticated(_grants("owner", *ALL_ACTIONS)), Unsupported(method="GET", route="/key/info")
    ) == Denied(reason="Personal access tokens cannot call GET /key/info")


def test_inference_that_has_the_gateway_run_mcp_tools_is_denied_whatever_the_token_is_granted() -> None:
    asks_the_gateway: Final = Inference(gateway_mcp_tools=True)
    assert authorize(_authenticated(_grants("owner", *ALL_ACTIONS)), asks_the_gateway) == Denied(
        reason="Personal access tokens cannot have the gateway run MCP tools"
    )
    assert authorize(_authenticated(_grants("owner", "models.read")), asks_the_gateway) == Denied(
        reason="This personal access token is not granted inference.invoke"
    )
