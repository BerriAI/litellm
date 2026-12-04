import pytest
from starlette.requests import Request

from litellm.proxy.auth.connected_app_admission import ConnectedAdmissionError, ConnectedRoute
from litellm.proxy.auth.connected_app_model_request import (
    InvalidConnectedModelRequest,
    validate_connected_model_request,
)
from litellm.proxy.auth.connected_app_models import connected_model_processing_request, dispatch_connected_model
from litellm.proxy.common_utils.http_parsing_utils import safe_get_request_headers
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


@pytest.mark.asyncio
async def test_connected_processing_preserves_consumed_body_without_exposing_cached_headers():
    body = b'{"model":"served"}'
    messages = iter(({"type": "http.request", "body": body},))

    async def receive():
        return next(messages)

    request = Request(
        {
            "type": "http",
            "headers": [(b"content-type", b"application/json"), (b"x-litellm-customer-member-id", b"other")],
        },
        receive,
    )
    assert "x-litellm-customer-member-id" in safe_get_request_headers(request)
    assert await request.body() == body

    filtered = connected_model_processing_request(request)
    assert safe_get_request_headers(filtered) == {"content-type": "application/json"}
    assert await filtered.body() == body


@pytest.mark.asyncio
async def test_connected_dispatch_requires_server_owned_delegated_policy():
    caller_fields = {
        "is_delegated": True,
        "requires_delegated_model_scope": True,
        "requires_delegated_budget_reservation": True,
    }
    auth = UserAPIKeyAuth.model_validate(caller_fields)
    assert not auth.is_delegated
    assert {"requires_delegated_model_scope", "requires_delegated_budget_reservation"}.isdisjoint(
        UserAPIKeyAuth.model_fields
    )
    request = Request({"type": "http"})
    with pytest.raises(ConnectedAdmissionError) as denied:
        await dispatch_connected_model(request, {}, "acompletion", auth)
    assert denied.value.status == 403


@pytest.mark.parametrize(
    "override",
    [
        {"api_key": "override"},
        {"api_base": "https://provider.example"},
        {"custom_llm_provider": "override"},
        {"user": "override"},
        {"metadata": {"user_api_key_team_id": "override"}},
        {"metadata": {"user_id": "override"}},
        {"extra_body": {"store": True}},
        {"previous_response_id": "resp_old"},
        {"conversation": "conv_old"},
        {"background": True},
        {"store": True},
        {"tools": [{"type": "mcp"}]},
        {"tools": [{"type": "file_search"}]},
        {"tools": [{"type": "code_interpreter", "container": "cntr_existing"}]},
        {"input": [{"type": "item_reference", "id": "item_old"}]},
    ],
)
def test_connected_responses_denies_routing_identity_and_stored_resource_overrides(override):
    with pytest.raises(InvalidConnectedModelRequest):
        validate_connected_model_request(ConnectedRoute.RESPONSES, {"model": "served", "input": "Hello", **override})


@pytest.mark.parametrize(
    "route, payload, expected",
    [
        (ConnectedRoute.CHAT, {"messages": [], "stream": True}, {"messages": [], "stream": True}),
        (
            ConnectedRoute.RESPONSES,
            {"input": "Hello", "metadata": {"label": "demo"}},
            {"input": "Hello", "metadata": {"label": "demo"}, "store": False},
        ),
        (
            ConnectedRoute.COMPACT,
            {"input": "Hello", "instructions": "Shorten"},
            {"input": "Hello", "instructions": "Shorten"},
        ),
        (
            ConnectedRoute.RESPONSES,
            {"input": "Hello", "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}]},
            {"input": "Hello", "tools": [{"type": "code_interpreter", "container": {"type": "auto"}}], "store": False},
        ),
    ],
)
def test_connected_model_requests_keep_foreground_payload(route, payload, expected):
    assert validate_connected_model_request(route, {"model": "served", **payload}) == {"model": "served", **expected}
