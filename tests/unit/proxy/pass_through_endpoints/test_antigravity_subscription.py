import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.pass_through_endpoints import antigravity_subscription as relay
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload


def test_disabled_route_does_not_accept_google_credentials(monkeypatch):
    monkeypatch.setattr(proxy_server, "general_settings", {})
    client = TestClient(proxy_server.app)

    assert client.get("/antigravity/code-assist/status").status_code == 404
    assert client.post("/antigravity/code-assist/v1internal:loadCodeAssist").status_code == 404


@pytest.mark.asyncio
async def test_code_assist_stream_uses_one_tokeninfo_lookup_and_records_separate_spend(monkeypatch, caplog):
    authorization = f"Bearer {uuid4().hex}"
    model = "gemini-2.5-flash"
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
                json={"aud": "client-id", "email": "tester@example.test", "email_verified": "true", "expires_in": 60},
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
    headers = {"Authorization": authorization, "x-litellm-api-key": "not-forwarded"}

    startup = client.post("/antigravity/code-assist/v1internal:loadCodeAssist", json={}, headers=headers)
    reply = client.post(
        "/antigravity/code-assist/v1internal:streamGenerateContent?alt=sse",
        json=request_body,
        headers=headers,
    )

    assert startup.json() == {"cloudaicompanionProject": "test-project"}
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
    assert (row["prompt_tokens"], row["completion_tokens"], row["total_tokens"]) == (100, 25, 125)
    assert row["spend"] > 0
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


@pytest.mark.parametrize(
    "method",
    ["fetchAdminControls", "fetchAvailableModels", "fetchUserInfo", "retrieveUserQuotaSummary"],
)
def test_relays_signed_in_eligibility_methods(monkeypatch, method):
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
        headers={"Authorization": authorization},
    )

    assert reply.status_code == 200
    assert reply.json() == output
    lookup.assert_awaited_once_with(where={"user_email": {"equals": "tester@example.test", "mode": "insensitive"}}, take=2)


def test_tokeninfo_refuses_wrong_audience_without_contacting_code_assist(monkeypatch):
    def wrong_audience(request):
        assert request.url.host == "oauth2.googleapis.com"
        return httpx.Response(
            200, json={"aud": "different-client", "email": "tester@example.test", "email_verified": "true"}
        )

    monkeypatch.setattr(proxy_server, "general_settings", {"antigravity_subscription_google_client_ids": ["client-id"]})
    monkeypatch.setattr(relay, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(wrong_audience)))

    reply = TestClient(proxy_server.app).post(
        "/antigravity/code-assist/v1internal:loadCodeAssist",
        headers={"Authorization": f"Bearer {uuid4().hex}"},
    )

    assert reply.status_code == 403
    assert reply.json() == {"detail": "Google account or OAuth client is not allowed."}
