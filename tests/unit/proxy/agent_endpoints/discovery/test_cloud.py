import json
import socket
from collections.abc import Mapping
from contextlib import nullcontext
from itertools import chain
from pathlib import Path
from typing import Final
from unittest.mock import Mock, patch
from urllib.parse import parse_qs

import httpx2 as httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat

from litellm.proxy.agent_discovery.cloud import Reader
from litellm.proxy.agent_discovery.contracts import Agent, DiscoverySource, Page, ScopeMismatch
from litellm.proxy.agent_discovery.replies import Retryable, Throttled

AWS: Final = DiscoverySource(
    provider="aws_agentcore", account="123456789012", region="us-east-1", name="Finance", credential_name="qa"
)


RUNTIME: Final = "Billing-abcdefghij"


ROW: Final = {
    "agentRuntimeId": RUNTIME,
    "agentRuntimeName": "Billing",
    "agentRuntimeVersion": "2",
    "agentRuntimeArn": AWS.runtime_prefix + RUNTIME,
}


@pytest.fixture
def foundry_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_TENANT_ID", "test-tenant")
    monkeypatch.setenv("AZURE_CLIENT_ID", "test-client")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "stub")


@pytest.mark.usefixtures("foundry_identity")
def test_foundry_preserves_first_identity_throttle_without_listing():
    source: Final = DiscoverySource(
        provider="azure_foundry", account="finance", project="Core", name="test", credential_name="qa"
    )
    response: Final = httpx.Response(429, headers={"Retry-After": "900"})
    with patch("httpx2.stream", return_value=nullcontext(response)) as stream, pytest.raises(Throttled) as error:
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
        provider="azure_foundry", account="finance", project="Core.Project_1", name="test", credential_name="qa"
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
    with patch("httpx2.stream", side_effect=chain.from_iterable((token, page) for page in responses)) as stream:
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
        provider="azure_foundry", account="finance", project="Core", name="test", credential_name="qa"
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
    with patch("httpx2.stream", side_effect=chain.from_iterable((token, page) for page in responses)):
        reader: Final = Reader(source)
        first: Final = reader.read_page(None)
        with pytest.raises(ValueError, match="duplicate agent"):
            reader.read_page(first.cursor)


def test_vertex_refresh_retries_only_confirmed_connection_failures():
    from litellm.proxy.agent_discovery.cloud import refresh_vertex_token

    url: Final = "https://oauth2.googleapis.com/token"
    with patch("httpx2.stream", side_effect=httpx.ConnectError("dns")), pytest.raises(Retryable) as retry:
        refresh_vertex_token(url, "POST", {}, b"")
    assert retry.value.retry_after == 0
    with patch("httpx2.stream", side_effect=httpx.ReadTimeout("lost")), pytest.raises(TimeoutError):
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
        credential_name="qa",
    )
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    account: Final = {
        "client_email": "<service-account>@<project>.iam.gserviceaccount.com",
        "private_key": key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode(),
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", json.dumps(account))
    responses: Final = [
        nullcontext(httpx.Response(200, json={"access_token": "issued", "expires_in": 3600})),
        nullcontext(httpx.Response(200, json=metadata)),
        nullcontext(httpx.Response(200, json={})),
    ]
    with patch("httpx2.stream", side_effect=responses) as stream:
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


AWS_OK: Final = {"ResponseMetadata": {"HTTPStatusCode": 200}}


class RuntimeClient:
    def __init__(self) -> None:
        self.list_agent_runtimes = Mock()
        self.get_agent_runtime = Mock()
        self.close = Mock()


@pytest.mark.parametrize("operation", ["sts", "list", "detail"])
@pytest.mark.parametrize("status", [202, 206])
def test_partial_aws_success_cannot_publish_inventory(operation: str, status: int):
    def metadata(call: str) -> Mapping[str, object]:
        return {"ResponseMetadata": {"HTTPStatusCode": status if call == operation else 200}}

    client: Final = RuntimeClient()
    client.list_agent_runtimes.return_value = {"agentRuntimes": [ROW], **metadata("list")}
    client.get_agent_runtime.return_value = {**ROW, **metadata("detail")}
    sts: Final = Mock(close=Mock(), get_caller_identity=Mock(return_value={"Account": AWS.account, **metadata("sts")}))
    with patch("boto3.client", side_effect=[sts, client]), pytest.raises(ValueError, match="unexpected AWS status"):
        Reader(AWS).read_page(None)
    if operation == "sts":
        client.list_agent_runtimes.assert_not_called()
    if operation != "detail":
        client.get_agent_runtime.assert_not_called()


def test_repeated_runtime_invalidates_scan_even_if_first_page_excluded_it_as_mcp():
    client: Final = RuntimeClient()
    client.list_agent_runtimes.return_value = {**AWS_OK, "agentRuntimes": [ROW], "nextToken": "more"}
    client.get_agent_runtime.return_value = {**AWS_OK, **ROW, "protocolConfiguration": {"serverProtocol": "MCP"}}
    sts: Final = Mock(close=Mock(), get_caller_identity=Mock(return_value={**AWS_OK, "Account": AWS.account}))
    reader: Final = Reader(AWS)
    with patch("boto3.client", side_effect=[sts, client, sts, client]):
        first: Final = reader.read_page(None)
        assert first == Page(agents=(), cursor="more")
        client.list_agent_runtimes.return_value = {**AWS_OK, "agentRuntimes": [ROW]}
        client.get_agent_runtime.return_value = {**AWS_OK, **ROW}
        with pytest.raises(ValueError, match="duplicate runtime"):
            reader.read_page(first.cursor)


def test_failed_aws_connection_is_a_retryable_transport_error():
    from botocore.exceptions import EndpointConnectionError

    with patch("boto3.client", side_effect=EndpointConnectionError(endpoint_url="https://test.invalid")):
        with pytest.raises(Retryable):
            Reader(AWS).read_page(None)


@pytest.mark.parametrize("code", ["Throttling", "ThrottlingException", "RequestLimitExceeded"])
def test_sts_throttle_preserves_shared_wait_even_on_http_400(code: str):
    from botocore.exceptions import ClientError

    denied: Final = ClientError(
        {
            "Error": {"Code": code},
            "ResponseMetadata": {
                "HTTPStatusCode": 400,
                "HTTPHeaders": {"retry-after": "90"},
                "RequestId": "test",
                "HostId": "test",
                "RetryAttempts": 0,
            },
        },
        "GetCallerIdentity",
    )
    sts: Final = Mock(close=Mock(), get_caller_identity=Mock(side_effect=denied))
    with patch("boto3.client", return_value=sts):
        with pytest.raises(Throttled) as error:
            Reader(AWS).read_page(None)
    assert error.value.retry_after == 90


def test_aws_rejects_wrong_account_before_listing():
    sts: Final = Mock(close=Mock(), get_caller_identity=Mock(return_value={**AWS_OK, "Account": "wrong"}))
    with patch("boto3.client", return_value=sts) as factory:
        with pytest.raises(ScopeMismatch):
            Reader(AWS).read_page(None)
    assert factory.call_count == 1


@pytest.mark.parametrize(
    "status,headers,expected",
    [
        (503, {"x-amz-retry-after": "4001"}, 5),
        (429, {"x-amz-retry-after": "90001"}, 91),
        (429, {"x-amz-retry-after": "8000", "retry-after": "10"}, 10),
        (429, {"x-amz-retry-after": "4001", "retry-after": "120 "}, 120),
        (429, {"x-amz-retry-after": "604800000"}, 86400),
        (503, {"x-amz-retry-after": "9" * 16}, 86400),
    ],
)
def test_aws_wait_rounds_milliseconds_up_to_whole_seconds(status: int, headers: Mapping[str, str], expected: int):
    from botocore.exceptions import ClientError

    denied: Final = ClientError(
        {
            "Error": {},
            "ResponseMetadata": {
                "HTTPStatusCode": status,
                "HTTPHeaders": dict(headers),
                "RequestId": "test",
                "HostId": "test",
                "RetryAttempts": 0,
            },
        },
        "GetCallerIdentity",
    )
    with patch("boto3.client", side_effect=denied):
        with pytest.raises(Throttled if status == 429 else Retryable) as error:
            Reader(AWS).read_page(None)
    assert error.value.retry_after == expected


FOUNDRY: Final = DiscoverySource(
    provider="azure_foundry", account="finance", project="Core", name="test", credential_name="qa"
)
VERTEX: Final = DiscoverySource(
    provider="vertex_ai",
    project="my-project",
    project_number="123",
    region="us-central1",
    name="test",
    credential_name="qa",
)
OVERSIZED: Final = b"x" * (8 * 1024 * 1024 + 1)
TOKEN: Final = {"access_token": "issued", "expires_in": 3600}
PROJECT: Final = {"name": "projects/123", "projectId": "my-project"}


@pytest.fixture
def vertex_identity(monkeypatch: pytest.MonkeyPatch) -> Mapping[str, str]:
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    account: Final = {
        "client_email": "<service-account>@<project>.iam.gserviceaccount.com",
        "private_key": key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode(),
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", json.dumps(account))
    return account


def reply(status: int = 200, content: bytes | None = None, body: object = None):
    return nullcontext(httpx.Response(status, content=json.dumps(body).encode() if content is None else content))


@pytest.mark.usefixtures("foundry_identity")
def test_foundry_reads_one_agent_at_a_time_after_an_oversized_page():
    listing: Final = {"data": [{"id": "1", "name": "Billing"}], "has_more": False, "last_id": "1"}
    responses: Final = [reply(body=TOKEN), reply(content=OVERSIZED), reply(body=listing)]
    with patch("httpx2.stream", side_effect=responses) as stream:
        page: Final = Reader(FOUNDRY).read_page("after-me")
    assert [agent.name for agent in page.agents] == ["Billing"]
    assert [call.kwargs["params"] for call in stream.call_args_list[1:]] == [
        {"api-version": "v1", "after": "after-me", "limit": "100"},
        {"api-version": "v1", "after": "after-me", "limit": "1"},
    ]
    assert [call.kwargs["follow_redirects"] for call in stream.call_args_list] == [False, False, False]
    listing_wait: Final = httpx.Timeout(4, connect=2)
    assert [call.kwargs["timeout"] for call in stream.call_args_list] == [4, listing_wait, listing_wait]


def test_vertex_reads_one_agent_at_a_time_after_an_oversized_page(vertex_identity: Mapping[str, str]):
    responses: Final = [reply(body=TOKEN), reply(body=PROJECT), reply(content=OVERSIZED), reply(body={})]
    with patch("httpx2.stream", side_effect=responses) as stream:
        assert Reader(VERTEX).read_page("next") == Page(agents=())
    assert [call.kwargs["params"] for call in stream.call_args_list[2:]] == [
        {"pageSize": "100", "pageToken": "next"},
        {"pageSize": "1", "pageToken": "next"},
    ]
    assert [call.kwargs["follow_redirects"] for call in stream.call_args_list] == [False, False, False, False]


@pytest.mark.usefixtures("foundry_identity")
@pytest.mark.parametrize("tenant", ["tenant/../other", "tenant?x=1", "-tenant", ""])
def test_foundry_sends_nothing_for_a_tenant_that_would_change_the_sign_in_url(
    monkeypatch: pytest.MonkeyPatch, tenant: str
):
    monkeypatch.setenv("AZURE_TENANT_ID", tenant)
    with patch("httpx2.stream") as stream, pytest.raises(PermissionError):
        Reader(FOUNDRY).read_page(None)
    stream.assert_not_called()


def test_vertex_sends_nothing_when_the_key_names_another_sign_in_address(
    vertex_identity: Mapping[str, str], monkeypatch: pytest.MonkeyPatch
):
    other: Final = {**vertex_identity, "token_uri": "https://tokens.example.invalid/token"}
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT_JSON", json.dumps(other))
    with patch("httpx2.stream") as stream, pytest.raises(PermissionError):
        Reader(VERTEX).read_page(None)
    stream.assert_not_called()


@pytest.mark.usefixtures("foundry_identity")
@pytest.mark.parametrize("status, body", [(400, {}), (200, {}), (200, {"access_token": " "})])
def test_foundry_sign_in_without_a_usable_token_is_denied_before_listing(status: int, body: Mapping[str, object]):
    with patch("httpx2.stream", return_value=reply(status, body=body)) as stream:
        with pytest.raises(PermissionError):
            Reader(FOUNDRY).read_page(None)
    assert stream.call_count == 1


@pytest.mark.parametrize("status, body", [(400, {"error": "invalid_grant"}), (200, {}), (200, {"access_token": " "})])
def test_vertex_sign_in_without_a_usable_token_is_denied_before_listing(
    vertex_identity: Mapping[str, str], status: int, body: Mapping[str, object]
):
    with patch("httpx2.stream", return_value=reply(status, body=body)) as stream:
        with pytest.raises(PermissionError):
            Reader(VERTEX).read_page(None)
    assert stream.call_count == 1


@pytest.mark.usefixtures("foundry_identity")
@pytest.mark.parametrize(
    "lost, expected",
    [
        (httpx.ConnectError("dns"), Retryable),
        (httpx.ReadTimeout("lost"), TimeoutError),
        (httpx.ReadError("reset"), OSError),
    ],
)
def test_foundry_lost_listing_reply_keeps_what_it_says_about_the_provider(
    lost: httpx.HTTPError, expected: type[Exception]
):
    with patch("httpx2.stream", side_effect=[reply(body=TOKEN), lost]), pytest.raises(expected) as error:
        Reader(FOUNDRY).read_page(None)
    assert type(error.value) is expected


@pytest.mark.usefixtures("foundry_identity")
def test_foundry_rejects_a_listing_with_a_repeated_field():
    listing: Final = b'{"data": [], "data": [], "has_more": false}'
    with patch("httpx2.stream", side_effect=[reply(body=TOKEN), reply(content=listing)]):
        with pytest.raises(ValueError, match="duplicate field"):
            Reader(FOUNDRY).read_page(None)


def test_vertex_refresh_sends_the_key_signature_only_as_a_post():
    from litellm.proxy.agent_discovery.cloud import refresh_vertex_token

    with patch("httpx2.stream") as stream, pytest.raises(PermissionError):
        refresh_vertex_token("https://oauth2.googleapis.com/token", "GET", {}, b"")
    stream.assert_not_called()


@pytest.mark.usefixtures("foundry_identity")
@pytest.mark.parametrize(
    ("answer", "raised"),
    [(socket.EAI_NONAME, ScopeMismatch), (socket.EAI_AGAIN, Retryable)],
    ids=["no_such_host", "lookup_failed"],
)
def test_foundry_account_whose_host_does_not_exist_is_a_wrong_scope(
    monkeypatch: pytest.MonkeyPatch, answer: int, raised: type[Exception]
) -> None:
    def unresolved(*args: object, **kwargs: object) -> object:
        raise socket.gaierror(answer, "synthetic lookup failure")

    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", unresolved)
    listing: Final = httpx.stream

    def stream(method: str, url: str, **kwargs: object) -> object:
        if method == "POST":
            return nullcontext(httpx.Response(200, json={"access_token": "issued"}))
        return listing(method, url, **kwargs)

    with patch("httpx2.stream", side_effect=stream), pytest.raises(raised):
        Reader(FOUNDRY).read_page(None)
