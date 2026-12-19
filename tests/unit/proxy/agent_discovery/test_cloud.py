import json
import time
from collections.abc import Mapping
from contextlib import nullcontext
from itertools import chain
from pathlib import Path
from typing import Final
from unittest.mock import patch
from urllib.parse import parse_qs

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat

from litellm.proxy.agent_discovery.cloud import Reader, Retryable, Throttled, response_payload
from litellm.proxy.agent_discovery.contracts import Agent, Page, ScopeMismatch, DiscoverySource


@pytest.fixture
def foundry_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_TENANT_ID", "test-tenant")
    monkeypatch.setenv("AZURE_CLIENT_ID", "test-client")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "stub")


@pytest.mark.usefixtures("foundry_identity")
def test_foundry_preserves_first_identity_throttle_without_listing():
    source: Final = DiscoverySource(
        provider="azure_foundry", account="finance", project="Core", name="test", identity_ref="qa"
    )
    response: Final = httpx.Response(429, headers={"Retry-After": "900"})
    with patch("httpx.stream", return_value=nullcontext(response)) as stream, pytest.raises(Throttled) as error:
        Reader(source).read_page(None)
    assert error.value.retry_after == 900
    assert stream.call_count == 1
    assert stream.call_args.args == ("POST", "https://login.microsoftonline.com/test-tenant/oauth2/v2.0/token")
    args: Final[Mapping[str, object]] = stream.call_args.kwargs
    body: Final = args["content"]
    assert isinstance(body, bytes)
    assert parse_qs(body.decode()) == {
        "scope": ["https://ai.azure.com/.default"],
        "grant_type": ["client_credentials"],
        "client_id": ["test-client"],
        "client_secret": ["stub"],
    }


@pytest.mark.usefixtures("foundry_identity")
def test_named_foundry_walk_uses_last_id_and_preserves_exact_project():
    source: Final = DiscoverySource(
        provider="azure_foundry", account="finance", project="Core.Project_1", name="test", identity_ref="qa"
    )
    responses: Final = [
        nullcontext(
            httpx.Response(
                200,
                json={
                    "data": [{"id": str(i), "name": name, "versions": {"latest": {"version": "3"}}}],
                    "has_more": i < 3,
                    "last_id": str(i),
                },
            )
        )
        for i, name in enumerate(("Billing", "Legal", "Support"), 1)
    ]
    token: Final = nullcontext(httpx.Response(200, json={"access_token": "stub"}))
    with patch("httpx.stream", side_effect=chain.from_iterable((token, page) for page in responses)) as stream:
        reader: Final = Reader(source)
        first: Final = reader.read_page(None)
        second: Final = reader.read_page(first.cursor)
        third: Final = reader.read_page(second.cursor)
    listings: Final = stream.call_args_list[1::2]
    assert [call.kwargs["params"] for call in listings] == [
        {"api-version": "v1", "limit": "100"},
        {"api-version": "v1", "limit": "100", "after": "1"},
        {"api-version": "v1", "limit": "100", "after": "2"},
    ]
    assert {call.args for call in listings} == {
        ("GET", "https://finance.services.ai.azure.com/api/projects/Core.Project_1/agents")
    }
    assert third == Page(
        agents=(Agent(external_id="azure_foundry/finance/Core.Project_1/Support", name="Support", version="3"),)
    )


@pytest.mark.usefixtures("foundry_identity")
def test_foundry_cannot_repeat_an_object_under_a_new_name_on_the_final_page():
    source: Final = DiscoverySource(
        provider="azure_foundry", account="finance", project="Core", name="test", identity_ref="qa"
    )
    responses: Final = [
        nullcontext(
            httpx.Response(
                200,
                json={"data": [{"id": "opaque", "name": name}], "has_more": more, "last_id": "opaque"},
            )
        )
        for name, more in (("Billing", True), ("Legal", False))
    ]
    token: Final = nullcontext(httpx.Response(200, json={"access_token": "stub"}))
    with patch("httpx.stream", side_effect=chain.from_iterable((token, page) for page in responses)):
        reader: Final = Reader(source)
        first: Final = reader.read_page(None)
        with pytest.raises(ValueError, match="duplicate agent"):
            reader.read_page(first.cursor)


def test_vertex_refresh_retries_only_confirmed_connection_failures():
    from litellm.proxy.agent_discovery.cloud import refresh_vertex_token

    url: Final = "https://oauth2.googleapis.com/token"
    with patch("httpx.stream", side_effect=httpx.ConnectError("dns")), pytest.raises(Retryable) as retry:
        refresh_vertex_token(url, "POST", {}, b"")
    assert retry.value.retry_after == 0
    with patch("httpx.stream", side_effect=httpx.ReadTimeout("lost")), pytest.raises(TimeoutError):
        refresh_vertex_token(url, "POST", {}, b"")


@pytest.mark.parametrize(
    "project, metadata, matches",
    [
        ("my-project", {"name": "projects/123", "projectId": "my-project"}, True),
        ("123", {"name": "projects/123", "projectId": "my-project"}, True),
        ("123", {"name": "projects/123", "projectId": "1wrong"}, False),
        ("123", {"name": "projects/123", "projectId": "short"}, False),
        ("123", {"name": "projects/123", "projectId": "a" * 31}, False),
        ("123", {"name": "projects/123", "projectId": "a" * 30}, True),
        ("123", {"name": "projects/123", "projectId": "abc-d1"}, True),
        ("123", {"name": "projects/123", "projectId": "abc-d-"}, False),
        ("123", {"name": "projects/456", "projectId": "my-project"}, False),
        ("my-project", {"name": "projects/456", "projectId": "my-project"}, False),
        ("my-project", {"name": "projects/123", "projectId": "other-project"}, False),
        ("my-project", {"name": "projects/123"}, False),
        ("my-project", {"name": "projects/123", "projectId": "my-project", "error": {}}, False),
    ],
)
def test_vertex_checks_project_before_listing_even_on_empty_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, project: str, metadata: Mapping[str, object], matches: bool
):
    source: Final = DiscoverySource(
        provider="vertex_ai",
        project=project,
        project_number="123",
        region="us-central1",
        name="test",
        identity_ref="qa",
    )
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    account: Final = {
        "client_email": "<service-account>@<project>.iam.gserviceaccount.com",
        "private_key": key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode(),
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    identity: Final = tmp_path / "identity.json"
    identity.write_text(json.dumps(account))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(identity))
    responses: Final = [
        nullcontext(httpx.Response(200, json={"access_token": "issued", "expires_in": 3600})),
        nullcontext(httpx.Response(200, json=metadata)),
        nullcontext(httpx.Response(200, json={})),
    ]
    with patch("httpx.stream", side_effect=responses) as stream:
        if not matches:
            with pytest.raises(ScopeMismatch):
                Reader(source).read_page(None)
            assert stream.call_count == 2
        else:
            assert Reader(source).read_page("next") == Page(agents=())
            assert stream.call_args_list[0].args == ("POST", "https://oauth2.googleapis.com/token")
            assert stream.call_args.kwargs["headers"] == {"Authorization": "Bearer issued"}
            assert stream.call_args.args == (
                "GET",
                f"https://us-central1-aiplatform.googleapis.com/v1/projects/{project}/locations/us-central1/reasoningEngines",
            )
            assert stream.call_args.kwargs["params"]["pageToken"] == "next"


@pytest.mark.parametrize(
    ("delay", "expected"),
    [("Fri, 31 Dec 9999 23:59:59 GMT", 253402300799), ("3000000000", 3000000000), ("9" * 5000, 999_999_999_999)],
    ids=["last-http-date", "past-signed-integer", "past-calendar"],
)
def test_long_provider_wait_preserves_the_deadline(delay: str, expected: int):
    response: Final = httpx.Response(429, headers={"Retry-After": delay})
    with patch("time.time", return_value=0), pytest.raises(Throttled) as error:
        response_payload(response)
    assert error.value.retry_after == expected


def test_throttle_has_priority_over_body_parsing():
    response: Final = httpx.Response(429, headers={"Retry-After": "90"}, stream=httpx.ByteStream(b"not json"))
    with pytest.raises(Throttled) as error:
        response_payload(response)
    assert error.value.retry_after == 90
    assert not response.is_stream_consumed


@pytest.mark.parametrize("status", [408, 429, 503])
@pytest.mark.parametrize("date", ["Sun Nov  6 08:49:37 1994", "Sun, 06 Nov 1994 08:49:37 GMT"])
def test_http_date_wait_uses_utc_and_rounds_up(status: int, date: str):
    response: Final = httpx.Response(status, headers={"Retry-After": date})
    try:
        with pytest.MonkeyPatch.context() as env, patch("time.time", return_value=784111687.5):
            env.setenv("TZ", "Asia/Tokyo")
            time.tzset()
            with pytest.raises(Throttled if status == 429 else Retryable) as error:
                response_payload(response)
            assert error.value.retry_after == 90
    finally:
        time.tzset()


@pytest.mark.parametrize("status", [401, 403])
def test_denied_listing_rejects_an_empty_page(status: int):
    with pytest.raises(PermissionError):
        response_payload(httpx.Response(status, json={}))


def test_only_complete_responses_within_the_byte_limit_are_accepted():
    payload: Final = b"a" * (2 * 1024 * 1024)
    assert response_payload(httpx.Response(200, content=payload)) == payload
    with pytest.raises(ValueError, match="too large"):
        response_payload(httpx.Response(200, content=payload + b"b"))
    with pytest.raises(ValueError, match="unexpected"):
        response_payload(httpx.Response(206, content=payload))
