import asyncio
import json
import secrets
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

import litellm
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.proxy.litellm_pre_call_utils import redact_credential_headers
from litellm.proxy.proxy_server import app
from litellm.proxy.utils import hash_token
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_BETA_HEADER, ANTHROPIC_OAUTH_TOKEN_PREFIX
from litellm.types.utils import CredentialItem

_AREA = "/anthropic/claude-code/personal/v1/messages"
_RETIRED_TOKEN = "x-litellm-claude-connection-token"


@pytest.fixture
def connected(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", secrets.token_urlsafe(32))
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="personal",
                credential_info={"custom_llm_provider": "anthropic"},
                credential_values={"anthropic_auth_type": "claude_subscription_per_user"},
            )
        ],
    )
    db = MagicMock()
    table = db.writer_db.litellm_userprovidercredentials
    table.upsert = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", db)
    upstream = AsyncMock(return_value=Response(status_code=204))
    monkeypatch.setattr("litellm.proxy.pass_through_endpoints.pass_through_endpoints.pass_through_request", upstream)
    key = secrets.token_urlsafe(32)
    auth = UserAPIKeyAuth(api_key=hash_token(key), user_role="internal_user", user_id="owner")
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: auth)
    client = TestClient(app)
    response = client.post("/credentials/personal/user_connection")
    assert response.status_code == 200
    row = SimpleNamespace(**table.upsert.await_args.kwargs["data"]["create"])
    table.find_unique = AsyncMock(return_value=row)
    headers = {
        "authorization": "Bearer " + ANTHROPIC_OAUTH_TOKEN_PREFIX + secrets.token_urlsafe(16),
        "anthropic-beta": "tools," + ANTHROPIC_OAUTH_BETA_HEADER,
        "x-litellm-api-key": key,
    }
    return client, headers, auth, table, upstream


@pytest.mark.parametrize("suffix", ["", "/count_tokens"])
def test_personal_route_only_forwards_client_auth_to_anthropic(connected, suffix):
    client, headers, _, table, upstream = connected
    headers.update(
        {
            "x-pass-x-api-key": "override",
            "x-pass-authorization": "override",
            _RETIRED_TOKEN: secrets.token_urlsafe(32),
        }
    )
    response = client.post(_AREA + suffix, headers=headers, json={"model": "claude-sonnet-4-6"})
    assert response.status_code == 204
    table.find_unique.assert_awaited_once_with(
        where={"user_id_credential_name": {"user_id": "owner", "credential_name": "personal"}}
    )
    kwargs = upstream.await_args.kwargs
    assert kwargs["target"] == "https://api.anthropic.com/v1/messages" + suffix
    assert kwargs["follow_redirects"] is False
    sent = kwargs["upstream_headers_filter"]({"x-api-key": "untrusted"})
    assert sent["authorization"] == headers["authorization"]
    assert sent["anthropic-beta"] == headers["anthropic-beta"]
    assert {_RETIRED_TOKEN, "x-litellm-api-key", "x-api-key", "x-pass-authorization"}.isdisjoint(sent)
    logged = redact_credential_headers(headers)
    for name in (_RETIRED_TOKEN, "x-litellm-api-key", "authorization"):
        assert headers[name] not in logged.values()


@pytest.mark.parametrize(
    "role,owner",
    [
        ("internal_user", "second"),
        ("proxy_admin", "second"),
        ("org_admin", "second"),
        ("proxy_admin", "default_user_id"),
        ("proxy_admin_viewer", "owner"),
        ("internal_user_viewer", "owner"),
    ],
)
def test_other_principals_cannot_use_the_owners_connection_even_with_a_misplaced_row(connected, role, owner):
    client, headers, auth, _, upstream = connected
    auth.user_id = owner
    auth.user_role = role
    response = client.post(_AREA, headers=headers, json={"user": "owner", "metadata": {"user_id": "owner"}})
    assert response.status_code == 403
    upstream.assert_not_awaited()


@pytest.mark.parametrize("role", ["proxy_admin", "org_admin"])
def test_an_admin_connects_and_uses_their_own_account(connected, role):
    client, headers, auth, table, upstream = connected
    auth.user_role = role
    auth.user_id = "admin"
    assert client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6"}).status_code == 403
    assert client.post("/credentials/personal/user_connection").status_code == 200
    table.find_unique.return_value = SimpleNamespace(**table.upsert.await_args.kwargs["data"]["create"])
    assert client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6"}).status_code == 204
    upstream.assert_awaited_once()


def test_access_follows_connect_and_disconnect_for_that_user_only(connected):
    client, headers, auth, table, upstream = connected
    rows = {}

    async def upsert(where, data):
        rows[tuple(where["user_id_credential_name"].values())] = SimpleNamespace(**data["create"])

    async def find_unique(where):
        return rows.get(tuple(where["user_id_credential_name"].values()))

    async def delete_many(where):
        rows.pop((where["user_id"], where["credential_name"]), None)

    table.upsert, table.find_unique, table.delete_many = upsert, find_unique, delete_many

    def status_as(user_id, method, path):
        auth.user_id = user_id
        return client.request(method, path, headers=headers).status_code

    connection = "/credentials/personal/user_connection"
    assert status_as("owner", "POST", _AREA) == 403
    assert status_as("owner", "POST", connection) == 200
    assert status_as("owner", "POST", _AREA) == 204
    assert status_as("second", "POST", _AREA) == 403
    assert status_as("second", "DELETE", connection) == 200
    assert status_as("owner", "POST", _AREA) == 204
    assert status_as("owner", "DELETE", connection) == 200
    assert status_as("owner", "POST", _AREA) == 403
    assert upstream.await_count == 2


def test_a_connection_made_while_tokens_existed_still_works_without_one(connected):
    client, headers, _, table, _ = connected
    stored = {"user_id": "owner", "credential_name": "personal", "grant_hash": hash_token(secrets.token_urlsafe(32))}
    table.find_unique.return_value.credential_b64 = encrypt_value_helper(json.dumps(stored))
    assert client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6"}).status_code == 204


@pytest.mark.parametrize(
    "role,user_id",
    [
        ("proxy_admin", "default_user_id"),
        ("proxy_admin", "env-admin"),
        ("proxy_admin_viewer", "owner"),
        ("internal_user_viewer", "owner"),
    ],
)
def test_shared_admin_identity_and_view_only_accounts_cannot_connect(connected, role, user_id, monkeypatch):
    monkeypatch.setenv("PROXY_ADMIN_ID", "env-admin")
    client, _, auth, table, _ = connected
    table.upsert.reset_mock()
    auth.user_id = user_id
    auth.user_role = role
    response = client.post("/credentials/personal/user_connection")
    assert response.status_code == 403
    assert "own LiteLLM user account" in response.text
    table.upsert.assert_not_awaited()


@pytest.mark.parametrize("missing", ["x-litellm-api-key", "anthropic-beta", "authorization"])
def test_no_gateway_api_key_fallback_when_a_personal_header_is_missing(connected, missing):
    client, headers, _, _, upstream = connected
    del headers[missing]
    assert client.post(_AREA, headers=headers, json={}).status_code in (401, 403)
    upstream.assert_not_awaited()


def test_no_fallback_with_override_revocation_or_unsupported_route(connected):
    client, headers, _, table, upstream = connected
    assert client.post(_AREA + "/extra", headers=headers, json={}).status_code == 404
    assert client.post(_AREA, headers={**headers, "x-api-key": "override"}, json={}).status_code == 401
    assert client.post(_AREA + "?key=override", headers=headers, json={}).status_code == 400
    table.find_unique.return_value = None
    assert client.post(_AREA, headers=headers, json={}).status_code == 403
    upstream.assert_not_awaited()


def test_streamed_personal_request_gets_keepalive_pings_while_anthropic_withholds_headers(connected, monkeypatch):
    client, headers, _, _, upstream = connected
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)

    async def anthropic_events():
        yield b"event: message_stop\n\n"

    async def slow_upstream(**_: object) -> StreamingResponse:
        await asyncio.sleep(0.3)
        return StreamingResponse(anthropic_events(), media_type="text/event-stream")

    upstream.side_effect = slow_upstream
    response = client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6", "stream": True})
    assert response.status_code == 200, response.text
    assert response.text.startswith(": ping\n\n"), response.text
    assert response.text.endswith("event: message_stop\n\n"), response.text


def test_unstreamed_personal_request_never_gets_keepalive_pings(connected, monkeypatch):
    client, headers, _, _, upstream = connected
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)

    async def slow_upstream(**_: object) -> Response:
        await asyncio.sleep(0.3)
        return Response(content=b'{"type":"message"}', media_type="application/json")

    upstream.side_effect = slow_upstream
    response = client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6"})
    assert response.text == '{"type":"message"}'


def test_anthropic_error_after_keepalive_pings_reaches_claude_code_as_an_error_event(connected, monkeypatch):
    client, headers, _, _, upstream = connected
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}

    async def anthropic_error():
        yield json.dumps(overloaded).encode()

    async def slow_upstream(**_: object) -> StreamingResponse:
        await asyncio.sleep(0.3)
        return StreamingResponse(anthropic_error(), status_code=529, media_type="application/json")

    upstream.side_effect = slow_upstream
    response = client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6", "stream": True})
    frames = [frame for frame in response.text.split("\n\n") if frame and frame != ": ping"]
    assert len(frames) == 1, response.text
    event, data = frames[0].split("\n")
    assert event == "event: error", response.text
    assert json.loads(data.removeprefix("data: ")) == overloaded, response.text


def test_unstreamed_success_after_keepalive_pings_reaches_claude_code_as_an_error_event(connected, monkeypatch):
    client, headers, _, _, upstream = connected
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)

    async def slow_upstream(**_: object) -> Response:
        await asyncio.sleep(0.3)
        return Response(
            json.dumps({"type": "message", "content": [{"type": "text", "text": "content_filter"}]}),
            media_type="application/json",
        )

    upstream.side_effect = slow_upstream
    response = client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6", "stream": True})
    frames = [frame for frame in response.text.split("\n\n") if frame and frame != ": ping"]
    assert len(frames) == 1, response.text
    event, data = frames[0].split("\n")
    assert event == "event: error", response.text
    assert json.loads(data.removeprefix("data: ")) == {
        "type": "error",
        "error": {"type": "api_error", "message": "Anthropic answered a streamed request without an event stream."},
    }, response.text


def test_personal_route_under_a_server_root_path_still_counts_as_client_oauth(monkeypatch):
    from starlette.requests import Request

    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import anthropic_route_uses_client_oauth

    monkeypatch.setattr("litellm.proxy.utils.get_server_root_path", lambda: "/gateway")

    async def generic_anthropic_credentials(*_: object) -> None:
        raise AssertionError("personal Claude Code traffic must not resolve the shared Anthropic credential")

    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.anthropic_route_auth_header",
        generic_anthropic_credentials,
    )
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/gateway/anthropic/claude-code/personal/v1/messages",
            "headers": [
                (b"authorization", ("Bearer " + ANTHROPIC_OAUTH_TOKEN_PREFIX + secrets.token_urlsafe(16)).encode())
            ],
        }
    )
    assert asyncio.run(anthropic_route_uses_client_oauth(request, UserAPIKeyAuth(user_id="owner"))) is True


def test_guardrail_block_after_keepalive_pings_reaches_claude_code_with_its_message(connected, monkeypatch):
    client, headers, _, _, upstream = connected
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)
    blocked = {"error": {"message": "Blocked by policy", "type": "content_filter", "guardrail_name": "pii"}}

    async def slow_upstream(**_: object) -> Response:
        await asyncio.sleep(0.3)
        return Response(json.dumps(blocked), media_type="application/json")

    upstream.side_effect = slow_upstream
    response = client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6", "stream": True})
    frames = [frame for frame in response.text.split("\n\n") if frame and frame != ": ping"]
    assert len(frames) == 1, response.text
    event, data = frames[0].split("\n")
    assert event == "event: error", response.text
    assert json.loads(data.removeprefix("data: ")) == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "Blocked by policy"},
    }, response.text


def test_guardrail_block_on_an_unstreamed_request_reaches_claude_code_as_an_anthropic_error(connected):
    client, headers, _, _, upstream = connected
    blocked = {"error": {"message": "Blocked by policy", "type": "content_filter", "guardrail_name": "pii"}}
    upstream.return_value = Response(
        json.dumps(blocked), media_type="application/json", headers={"x-litellm-call-id": "call-1"}
    )
    response = client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6"})
    assert response.status_code == 400, response.text
    assert response.headers["x-litellm-call-id"] == "call-1"
    assert response.json() == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "Blocked by policy", "litellm_call_id": "call-1"},
    }, response.text


@pytest.mark.parametrize(
    ("configured", "expected"),
    [(["pii"], {"pii": None}), ({"pii": {"request_fields": ["messages"]}}, {"pii": {"request_fields": ["messages"]}})],
)
def test_relay_runs_the_guardrails_of_a_configured_anthropic_pass_through_endpoint(
    connected, monkeypatch, configured, expected
):
    client, headers, _, _, upstream = connected
    route = {
        "endpoint_id": "dlp",
        "path": "/anthropic",
        "type": "subpath",
        "methods": ["POST"],
        "auth": True,
        "passthrough_params": {"guardrails": configured},
    }
    monkeypatch.setattr(
        "litellm.proxy.pass_through_endpoints.pass_through_endpoints._registered_pass_through_routes",
        {"dlp:subpath:/anthropic:POST": route},
    )
    response = client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6"})
    assert response.status_code == 204, response.text
    assert upstream.await_args.kwargs["guardrails_config"] == expected


def test_relay_runs_no_pass_through_guardrails_when_none_are_configured(connected):
    client, headers, _, _, upstream = connected
    response = client.post(_AREA, headers=headers, json={"model": "claude-sonnet-4-6"})
    assert response.status_code == 204, response.text
    assert upstream.await_args.kwargs["guardrails_config"] is None
