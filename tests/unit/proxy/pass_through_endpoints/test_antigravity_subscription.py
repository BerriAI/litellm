import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs
from uuid import uuid4

import httpx
import litellm
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy import proxy_server
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.pass_through_endpoints import antigravity_subscription as relay
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, hash_token


@pytest.fixture
def relay_key(monkeypatch):
    key = uuid4().hex

    async def standard_auth(request, api_key, azure, anthropic, google, apim, custom_key):
        assert custom_key == key
        return UserAPIKeyAuth(api_key=hash_token(key), user_id="test-user", team_id="test-team")

    monkeypatch.setattr(relay, "user_api_key_auth", standard_auth)
    return key


def test_disabled_route_does_not_accept_google_credentials(monkeypatch):
    monkeypatch.setattr(proxy_server, "general_settings", {})
    client = TestClient(proxy_server.app)

    assert client.get("/antigravity/code-assist/status").status_code == 404
    assert client.post("/antigravity/code-assist/v1internal:loadCodeAssist").status_code == 404


@pytest.mark.asyncio
async def test_code_assist_reuses_client_without_environment_proxies_redirects_or_cookies():
    url = "https://cloudcode-pa.googleapis.com/v1internal:loadCodeAssist"
    async with relay._client() as client:
        client.cookies.extract_cookies(
            httpx.Response(200, headers={"set-cookie": "session=one; Path=/"}, request=httpx.Request("POST", url))
        )

        assert relay._client() is client
        assert not client.trust_env
        assert not client.follow_redirects
        assert "cookie" not in client.build_request("POST", url).headers


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-2.5-flash", "unmapped-subscription-model"])
async def test_code_assist_stream_uses_one_tokeninfo_lookup_and_records_separate_spend(
    monkeypatch, caplog, relay_key, model
):
    authorization = f"Bearer {uuid4().hex}"
    request_body = {"model": model, "project": "test-project", "request": {"contents": []}}
    event = {
        "response": {
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 20,
                "thoughtsTokenCount": 5,
                "totalTokenCount": 125,
            }
        }
    }
    sse = f"data: {json.dumps(event)}\r\n\r\n".encode()
    seen = []

    def mock_google(request):
        seen.append(str(request.url))
        assert "x-litellm-api-key" not in request.headers
        if request.url.host == "oauth2.googleapis.com":
            assert parse_qs(request.content.decode()) == {"access_token": [authorization.split()[1]]}
            return httpx.Response(
                200,
                json={"aud": "client-id", "email": "test_er@example.test", "email_verified": "true", "expires_in": 60},
            )
        assert request.headers["Authorization"] == authorization
        if request.url.path.endswith(":loadCodeAssist"):
            return httpx.Response(200, json={"cloudaicompanionProject": "test-project"})
        assert dict(request.url.params) == {"alt": "sse"}
        assert json.loads(request.content) == request_body
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    lookup = AsyncMock(return_value=[SimpleNamespace(user_id="test-user")])
    monkeypatch.setattr(proxy_server, "general_settings", {"antigravity_subscription_google_client_ids": ["client-id"]})
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=SimpleNamespace(litellm_usertable=SimpleNamespace(find_many=lookup))),
    )
    monkeypatch.setattr(relay, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(mock_google)))
    rows = []

    async def write_callback(kwargs, response, start_time, end_time):
        rows.append(get_logging_payload(dict(kwargs), response, start_time, end_time))

    monkeypatch.setattr(relay._SPEND_LOGGER, "async_log_success_event", write_callback)
    client = TestClient(proxy_server.app)
    headers = {"Authorization": authorization, "x-litellm-api-key": relay_key}

    startup = client.post("/antigravity/code-assist/v1internal:loadCodeAssist", json={}, headers=headers)
    reply = client.post(
        "/antigravity/code-assist/v1internal:streamGenerateContent?alt=sse",
        json=request_body,
        headers=headers,
    )

    assert startup.json() == {"cloudaicompanionProject": "test-project"}
    assert lookup.await_args.kwargs["where"]["user_email"]["equals"] == r"test\_er@example.test"
    assert reply.content == sse
    assert seen == [
        "https://oauth2.googleapis.com/tokeninfo",
        "https://cloudcode-pa.googleapis.com/v1internal:loadCodeAssist",
        "https://cloudcode-pa.googleapis.com/v1internal:streamGenerateContent?alt=sse",
    ]
    assert len(rows) == 1
    row = rows[0]
    assert row["call_type"] == "antigravity_subscription_list_price_estimate"
    assert row["model"] == model
    assert row["user"] == "test-user"
    assert row["team_id"] == "test-team"
    assert row["api_key"] == hash_token(relay_key)
    assert json.loads(row["metadata"])["user_api_key_user_email"] == "test_er@example.test"
    assert relay_key not in repr(row)
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (100, 25, 125)
    unknown_price = model == "unmapped-subscription-model"
    assert json.loads(row["metadata"])["subscription_price_unknown"] is unknown_price
    assert (row["spend"] == 0) is unknown_price
    assert authorization not in repr(row)
    payg = get_logging_payload(
        {
            "call_type": "agenerate_content_stream",
            "model": model,
            "custom_llm_provider": "gemini",
            "response_cost": row["spend"],
            "litellm_params": {"metadata": {"user_api_key_user_id": "test-user"}},
        },
        {"usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125}},
        row["startTime"],
        row["endTime"],
    )
    assert payg["model"] == row["model"]
    writer = DBSpendUpdateWriter()
    prisma = SimpleNamespace(get_request_status=lambda _: "success")
    subscription_bucket = await writer._common_add_spend_log_transaction_to_daily_transaction(row, prisma)
    payg_bucket = await writer._common_add_spend_log_transaction_to_daily_transaction(payg, prisma)
    assert subscription_bucket is not None and payg_bucket is not None
    assert subscription_bucket["endpoint"] == "Antigravity subscription (Gemini list-price estimate)"
    assert payg_bucket["endpoint"] == "/models/{model}:streamGenerateContent"
    assert subscription_bucket["model"] == payg_bucket["model"] == model
    assert authorization.split()[1] not in caplog.text


@pytest.mark.asyncio
async def test_code_assist_interrupted_stream_propagates_error_without_recording_success(monkeypatch):
    class InterruptedStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'data: {"response":{"usageMetadata":{"totalTokenCount":125}}}\n\n'
            raise httpx.RemoteProtocolError("upstream disconnected")

        async def aclose(self):
            self.closed = True

    upstream = InterruptedStream()
    reply = httpx.Response(200, stream=upstream)
    write = AsyncMock()
    monkeypatch.setattr(relay._SPEND_LOGGER, "async_log_success_event", write)
    response = relay._stream(
        reply,
        UserAPIKeyAuth(user_id="test-user"),
        "test@example.test",
        "gemini-2.5-flash",
        datetime(2026, 1, 1, tzinfo=timezone.utc),
        "https://cloudcode-pa.googleapis.com",
    )

    assert (await anext(response)).startswith(b"data: ")
    with pytest.raises(httpx.RemoteProtocolError, match="upstream disconnected"):
        await anext(response)
    assert upstream.closed
    write.assert_not_awaited()


def test_code_assist_returns_redacted_quota_error_with_retry_guidance(monkeypatch, relay_key):
    token = uuid4().hex

    def mock_google(request):
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(
                200, json={"aud": "client-id", "email": "tester@example.test", "email_verified": True, "expires_in": 60}
            )
        return httpx.Response(
            429, json={"error": {"message": f"Quota exhausted for {token}"}}, headers={"Retry-After": "30"}
        )

    lookup = AsyncMock(return_value=[SimpleNamespace(user_id="test-user")])
    monkeypatch.setattr(proxy_server, "general_settings", {"antigravity_subscription_google_client_ids": ["client-id"]})
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=SimpleNamespace(litellm_usertable=SimpleNamespace(find_many=lookup))),
    )
    monkeypatch.setattr(relay, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(mock_google)))
    client = TestClient(proxy_server.app)
    response = client.post(
        "/antigravity/code-assist/v1internal:loadCodeAssist",
        json={},
        headers={"Authorization": f"Bearer {token}", "x-litellm-api-key": relay_key},
    )

    assert response.status_code == 429
    assert response.headers["Retry-After"] == "30"
    assert response.json() == {"error": {"code": 429, "message": "Quota exhausted for [REDACTED]"}}


@pytest.mark.parametrize("method", ["generateContent", "streamGenerateContent"])
@pytest.mark.parametrize("default_on", [True, False])
def test_code_assist_pre_call_guardrail_blocks_before_google(monkeypatch, relay_key, method, default_on):
    class BlockPrompt(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            assert data["request"]["contents"] == [{"role": "user", "parts": [{"text": "blocked prompt"}]}]
            raise HTTPException(400, "Blocked by the configured guardrail.")

    def mock_google(request):
        assert request.url.host == "oauth2.googleapis.com", "Blocked inference reached Google Code Assist"
        return httpx.Response(
            200, json={"aud": "client-id", "email": "tester@example.test", "email_verified": True, "expires_in": 60}
        )

    guardrail = BlockPrompt(
        guardrail_name="block-prompt", default_on=default_on, event_hook=GuardrailEventHooks.pre_call
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    if not default_on:
        standard_auth = relay.user_api_key_auth

        async def auth_with_guardrail(*args):
            auth = await standard_auth(*args)
            return auth.model_copy(update={"team_metadata": {"guardrails": ["block-prompt"]}})

        monkeypatch.setattr(relay, "user_api_key_auth", auth_with_guardrail)
        monkeypatch.setattr(proxy_server, "premium_user", True)
    lookup = AsyncMock(return_value=[SimpleNamespace(user_id="test-user")])
    monkeypatch.setattr(proxy_server, "general_settings", {"antigravity_subscription_google_client_ids": ["client-id"]})
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=SimpleNamespace(litellm_usertable=SimpleNamespace(find_many=lookup))),
    )
    monkeypatch.setattr(relay, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(mock_google)))

    body = {
        "model": "gemini-2.5-flash",
        "request": {"contents": [{"role": "user", "parts": [{"text": "blocked prompt"}]}]},
    }
    headers = {"Authorization": f"Bearer {uuid4().hex}", "x-litellm-api-key": relay_key}
    response = TestClient(proxy_server.app).post(
        f"/antigravity/code-assist/v1internal:{method}", json=body, headers=headers
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "Blocked by the configured guardrail."}


@pytest.mark.parametrize(
    ("method", "status", "detail"),
    [
        ("generateContent", 400, "Blocked response."),
        ("streamGenerateContent", 403, "This Code Assist method cannot enforce the configured guardrails."),
    ],
)
def test_code_assist_does_not_release_output_unchecked(monkeypatch, relay_key, method, status, detail):
    provider_reply = {"response": {"candidates": [{"content": {"parts": [{"text": "blocked output"}]}}]}}

    class BlockOutput(CustomGuardrail):
        async def apply_guardrail(self, inputs, request_data, input_type, logging_obj=None):
            assert input_type == "response"
            assert json.loads(inputs["texts"][0]) == provider_reply
            raise HTTPException(400, "Blocked response.")

    def mock_google(request):
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(
                200, json={"aud": "client-id", "email": "tester@example.test", "email_verified": True, "expires_in": 60}
            )
        assert method == "generateContent", "Unsupported stream reached Google Code Assist"
        return httpx.Response(200, json=provider_reply)

    guardrail = BlockOutput(guardrail_name="block-output", default_on=True, event_hook=GuardrailEventHooks.post_call)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr(proxy_server, "general_settings", {"antigravity_subscription_google_client_ids": ["client-id"]})
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(
            db=SimpleNamespace(
                litellm_usertable=SimpleNamespace(
                    find_many=AsyncMock(return_value=[SimpleNamespace(user_id="test-user")])
                )
            )
        ),
    )
    monkeypatch.setattr(relay, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(mock_google)))

    response = TestClient(proxy_server.app).post(
        f"/antigravity/code-assist/v1internal:{method}",
        json={"model": "gemini-2.5-flash", "request": {"contents": []}},
        headers={"Authorization": f"Bearer {uuid4().hex}", "x-litellm-api-key": relay_key},
    )

    assert response.status_code == status
    assert response.json() == {"detail": detail}


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_bytes", [0, 1])
async def test_code_assist_bounds_decoded_nonstreaming_response(monkeypatch, extra_bytes):
    chunk_size = relay._RESPONSE_CHUNK_SIZE
    monkeypatch.setattr(relay, "_MAX_BODY", chunk_size + 1)
    content = b"x" * (chunk_size + 1 + extra_bytes)
    reply = httpx.Response(200, content=content)
    chunks = relay._bounded_response_chunks(reply)

    assert await anext(chunks) == content[:chunk_size]
    if extra_bytes:
        with pytest.raises(relay.HTTPException, match=r"Code Assist response is too large\."):
            await anext(chunks)
    else:
        assert tuple([chunk async for chunk in chunks]) == (b"x",)


@pytest.mark.parametrize(
    "method",
    ["fetchAdminControls", "fetchAvailableModels", "fetchUserInfo", "retrieveUserQuotaSummary"],
)
def test_relays_signed_in_eligibility_methods(monkeypatch, method, relay_key):
    authorization = f"Bearer {uuid4().hex}"
    body = {"project": "test-project"}
    output = {"test": "eligibility-response"}
    upstream = "https://daily-cloudcode-pa.googleapis.com"

    def mock_google(request):
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(
                200,
                json={
                    "aud": "client-id",
                    "azp": "client-id",
                    "email": "tester@example.test",
                    "email_verified": True,
                    "expires_in": 60,
                },
            )
        assert request.url == httpx.URL(f"{upstream}/v1internal:{method}")
        assert request.headers["Authorization"] == authorization
        assert json.loads(request.content) == body
        return httpx.Response(200, json=output)

    monkeypatch.setattr(
        proxy_server,
        "general_settings",
        {
            "antigravity_subscription_google_client_ids": ["client-id"],
            "antigravity_subscription_use_daily_upstream": True,
        },
    )
    lookup = AsyncMock(return_value=[SimpleNamespace(user_id="test-user")])
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=SimpleNamespace(litellm_usertable=SimpleNamespace(find_many=lookup))),
    )
    monkeypatch.setattr(relay, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(mock_google)))
    client = TestClient(proxy_server.app)

    reply = client.post(
        f"/antigravity/code-assist/v1internal:{method}",
        json=body,
        headers={"Authorization": authorization, "x-litellm-api-key": relay_key},
    )

    assert reply.status_code == 200
    assert reply.json() == output
    lookup.assert_awaited_once_with(
        where={"user_email": {"equals": "tester@example.test", "mode": "insensitive"}}, take=2
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("overflow", [False, True])
async def test_relay_caps_request_body_before_forwarding(monkeypatch, relay_key, chunked, overflow):
    token = uuid4().hex
    body = b"{}" + b" " * (16 * 1024 * 1024 - 2)

    def mock_google(request):
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(
                200, json={"aud": "client-id", "email": "tester@example.test", "email_verified": True, "expires_in": 60}
            )
        assert not overflow
        assert request.content == body
        return httpx.Response(200, json={})

    async def chunks():
        yield body[:2]
        yield body[2:]
        if overflow:
            yield b" "
            pytest.fail("Relay continued reading after exceeding the request size limit")

    monkeypatch.setattr(proxy_server, "general_settings", {"antigravity_subscription_google_client_ids": ["client-id"]})
    lookup = AsyncMock(return_value=[SimpleNamespace(user_id="test-user")])
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(db=SimpleNamespace(litellm_usertable=SimpleNamespace(find_many=lookup))),
    )
    monkeypatch.setattr(relay, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(mock_google)))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://test") as client:
        reply = await client.post(
            "/antigravity/code-assist/v1internal:loadCodeAssist",
            content=chunks() if chunked else body + (b" " if overflow else b""),
            headers={
                "Authorization": f"Bearer {token}",
                "x-litellm-api-key": relay_key,
                "content-type": "application/json",
            },
        )

    assert reply.status_code == (413 if overflow else 200)
    if not overflow or not chunked:
        assert lookup.await_count == (0 if overflow else 1)


def test_tokeninfo_refuses_wrong_audience_without_contacting_code_assist(monkeypatch, relay_key):
    def wrong_audience(request):
        assert request.url.host == "oauth2.googleapis.com"
        return httpx.Response(
            200, json={"aud": "different-client", "email": "tester@example.test", "email_verified": "true"}
        )

    monkeypatch.setattr(proxy_server, "general_settings", {"antigravity_subscription_google_client_ids": ["client-id"]})
    monkeypatch.setattr(relay, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(wrong_audience)))

    reply = TestClient(proxy_server.app).post(
        "/antigravity/code-assist/v1internal:loadCodeAssist",
        json={},
        headers={"Authorization": f"Bearer {uuid4().hex}", "x-litellm-api-key": relay_key},
    )

    assert reply.status_code == 403
    assert reply.json() == {"detail": "Google account or OAuth client is not allowed."}


def test_google_token_alone_does_not_authenticate_to_litellm(monkeypatch):
    monkeypatch.setattr(proxy_server, "general_settings", {"antigravity_subscription_google_client_ids": ["client-id"]})
    response = TestClient(proxy_server.app).post(
        "/antigravity/code-assist/v1internal:loadCodeAssist",
        json={},
        headers={"Authorization": f"Bearer {uuid4().hex}"},
    )
    assert response.status_code == 401
    assert response.json() == {"detail": "A LiteLLM key is required in x-litellm-api-key."}


def test_verified_google_account_must_belong_to_key_owner(monkeypatch, relay_key):
    def tokeninfo(request):
        assert request.url.host == "oauth2.googleapis.com"
        return httpx.Response(
            200, json={"aud": "client-id", "email": "other@example.test", "email_verified": True, "expires_in": 60}
        )

    monkeypatch.setattr(proxy_server, "general_settings", {"antigravity_subscription_google_client_ids": ["client-id"]})
    monkeypatch.setattr(
        proxy_server,
        "prisma_client",
        SimpleNamespace(
            db=SimpleNamespace(
                litellm_usertable=SimpleNamespace(find_many=AsyncMock(return_value=[{"user_id": "other"}]))
            )
        ),
    )
    monkeypatch.setattr(relay, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(tokeninfo)))
    reply = TestClient(proxy_server.app).post(
        "/antigravity/code-assist/v1internal:loadCodeAssist",
        json={},
        headers={"Authorization": f"Bearer {uuid4().hex}", "x-litellm-api-key": relay_key},
    )
    assert reply.status_code == 403
    assert reply.json() == {"detail": "The LiteLLM key and Google account must belong to the same user."}
