import json
from collections.abc import Mapping
from typing import Final

import httpx2 as httpx
import pytest

from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.count_tokens.mantle_handler import BedrockMantleCountTokensHandler
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.llms.anthropic import (
    ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
    ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,
)
from tests.unit.llms.bedrock.event_loop_probe import host_in_loop_probing_vault

MANTLE_COUNT_URL: Final = "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages/count_tokens"
LITELLM_PARAMS: Final = {
    "aws_access_key_id": "AKIATESTACCESSKEY",
    "aws_secret_access_key": "test-secret",
    "aws_region_name": "us-east-1",
}
REQUEST: Final[dict[str, object]] = {
    "model": "global.anthropic.claude-opus-4-8",
    "messages": [{"role": "user", "content": "The quick brown fox"}],
    "system": "You are a terse assistant.",
    "tools": [{"name": "get_weather", "input_schema": {"type": "object", "properties": {}}}],
}


class _MantleEndpoint:
    def __init__(self, status_code: int, body: Mapping[str, object]) -> None:
        self.status_code: Final = status_code
        self.body: Final = body
        self.requests: tuple[httpx.Request, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        return httpx.Response(self.status_code, json=dict(self.body), request=request)

    def only_request(self) -> httpx.Request:
        assert len(self.requests) == 1, self.requests
        return self.requests[0]


def _client(endpoint: _MantleEndpoint) -> AsyncHTTPHandler:
    return AsyncHTTPHandler(transport=httpx.MockTransport(endpoint))


@pytest.fixture(autouse=True)
def _sigv4_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)


@pytest.mark.asyncio
async def test_counts_on_mantle_with_the_base_model_and_the_deployment_credentials() -> None:
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 2177})

    result: Final = await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data=dict(REQUEST),
        litellm_params=dict(LITELLM_PARAMS),
        resolved_model="anthropic.claude-opus-4-8",
        client=_client(mantle),
    )

    assert result == {"input_tokens": 2177}
    posted: Final = mantle.only_request()
    assert str(posted.url) == MANTLE_COUNT_URL
    assert posted.headers["Authorization"].startswith("AWS4-HMAC-SHA256")
    assert "us-east-1/bedrock/aws4_request" in posted.headers["Authorization"]
    assert posted.headers["anthropic-version"] == "2023-06-01"
    assert json.loads(posted.content) == {
        "model": "anthropic.claude-opus-4-8",
        "messages": REQUEST["messages"],
        "system": REQUEST["system"],
        "tools": REQUEST["tools"],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resolved_model",
    ["anthropic.claude-opus-4-8", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"],
)
async def test_counts_tools_the_way_mantle_messages_sends_them(resolved_model: str) -> None:
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 11})
    schema: Final = {"type": "object", "properties": {}}

    await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data={
            **REQUEST,
            "tools": [
                {"name": "eager", "input_schema": schema, "custom": {"eager_input_streaming": True}},
                {"name": "deferred", "input_schema": schema, "custom": {"defer_loading": True}},
            ],
        },
        litellm_params=dict(LITELLM_PARAMS),
        resolved_model=resolved_model,
        client=_client(mantle),
    )

    assert json.loads(mantle.only_request().content)["tools"] == [
        {"name": "eager", "input_schema": schema},
        {"name": "deferred", "input_schema": schema, "defer_loading": True},
    ]


@pytest.mark.asyncio
async def test_bedrock_mantle_api_base_env_names_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEDROCK_MANTLE_API_BASE", "https://vpce-abc.bedrock-mantle.us-east-1.vpce.api.aws")
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 3})

    await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data=dict(REQUEST),
        litellm_params=dict(LITELLM_PARAMS),
        resolved_model="anthropic.claude-opus-4-8",
        client=_client(mantle),
    )

    assert (
        str(mantle.only_request().url)
        == "https://vpce-abc.bedrock-mantle.us-east-1.vpce.api.aws/anthropic/v1/messages/count_tokens"
    )


@pytest.mark.asyncio
async def test_non_200_answers_raise_bedrock_error_with_mantle_status() -> None:
    mantle: Final = _MantleEndpoint(
        404, {"type": "error", "error": {"type": "not_found_error", "message": "does not exist"}}
    )

    with pytest.raises(BedrockError) as raised:
        await BedrockMantleCountTokensHandler().handle_count_tokens_request(
            request_data=dict(REQUEST),
            litellm_params=dict(LITELLM_PARAMS),
            resolved_model="anthropic.claude-sonnet-5-5",
            client=_client(mantle),
        )

    assert raised.value.status_code == 404
    assert "does not exist" in raised.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thinking", "expected_beta"),
    [
        ({"type": "adaptive", "display": "updates"}, ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER),
        (
            {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}},
            ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
        ),
    ],
    ids=["display_updates", "block_binding"],
)
async def test_a_beta_thinking_field_counts_with_the_beta_mantle_inference_sends(
    thinking: dict[str, object], expected_beta: str
) -> None:
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 2177})

    await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data={**REQUEST, "thinking": thinking},
        litellm_params=dict(LITELLM_PARAMS),
        resolved_model="anthropic.claude-opus-4-8",
        client=_client(mantle),
    )

    posted: Final = mantle.only_request()
    assert json.loads(posted.content)["thinking"] == thinking
    assert expected_beta in posted.headers["anthropic-beta"].split(",")


@pytest.mark.asyncio
async def test_region_and_endpoint_lookups_leave_the_event_loop_free(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    vault: Final = host_in_loop_probing_vault(monkeypatch, "AWS_REGION_NAME", "BEDROCK_MANTLE_API_BASE")
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 2177})

    result = await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data={**REQUEST, "model": "global.anthropic.claude-opus-5-5"},
        litellm_params={key: value for key, value in LITELLM_PARAMS.items() if key != "aws_region_name"},
        resolved_model="anthropic.claude-opus-5-5",
        client=_client(mantle),
    )

    assert vault.read.is_set()
    assert not vault.read_on_loop.is_set()
    assert result == {"input_tokens": 2177}
    assert str(mantle.only_request().url) == MANTLE_COUNT_URL


_DEPLOYMENT_CREDENTIALS: Final = {
    "aws_access_key_id": "<AWS_ACCESS_KEY_ID>",
    "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>",
}


@pytest.fixture
def _no_ambient_mantle_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("BEDROCK_MANTLE_API_KEY", "BEDROCK_MANTLE_REGION", "AWS_REGION_NAME", "AWS_REGION"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_ambient_mantle_settings")
@pytest.mark.parametrize(
    ("deployment", "expected_url", "expected_region"),
    [
        (
            {"model": "bedrock_mantle/us-gov-west-1/anthropic.claude-opus-5-5"},
            "https://bedrock-mantle.us-gov-west-1.api.aws/anthropic/v1/messages/count_tokens",
            "us-gov-west-1",
        ),
        (
            {
                "model": "bedrock_mantle/anthropic.claude-opus-5-5",
                "api_base": "https://bedrock-mantle.eu-west-1.api.aws/v1",
            },
            "https://bedrock-mantle.eu-west-1.api.aws/anthropic/v1/messages/count_tokens",
            "eu-west-1",
        ),
        (
            {
                "model": "bedrock_mantle/anthropic.claude-opus-5-5",
                "api_base": "https://bedrock-mantle.ap-southeast-2.api.aws/openai/v1",
            },
            "https://bedrock-mantle.ap-southeast-2.api.aws/anthropic/v1/messages/count_tokens",
            "ap-southeast-2",
        ),
        (
            {
                "model": "bedrock_mantle/anthropic.claude-opus-5-5",
                "api_base": "https://mantle.internal.example.com/v1",
                "aws_region_name": "eu-central-1",
            },
            "https://mantle.internal.example.com/anthropic/v1/messages/count_tokens",
            "eu-central-1",
        ),
        (
            {
                "model": "anthropic.claude-opus-5-5",
                "custom_llm_provider": "bedrock_mantle",
                "api_base": "https://mantle.internal.example.com",
                "aws_region_name": "us-west-2",
            },
            "https://mantle.internal.example.com/anthropic/v1/messages/count_tokens",
            "us-west-2",
        ),
    ],
    ids=["region-prefix", "public-host-v1", "public-host-openai-v1", "custom-host", "custom-llm-provider"],
)
async def test_bedrock_mantle_deployment_counts_where_its_inference_goes_signed_for_that_region(
    deployment: dict[str, str], expected_url: str, expected_region: str
) -> None:
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 27})

    result: Final = await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data=dict(REQUEST),
        litellm_params={**_DEPLOYMENT_CREDENTIALS, **deployment},
        resolved_model="anthropic.claude-opus-5-5",
        client=_client(mantle),
    )

    assert result == {"input_tokens": 27}
    posted: Final = mantle.only_request()
    assert str(posted.url) == expected_url
    assert f"/{expected_region}/bedrock/aws4_request" in posted.headers["Authorization"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_ambient_mantle_settings")
async def test_bedrock_mantle_deployment_counts_with_the_mantle_api_key_its_inference_uses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", "<BEDROCK_MANTLE_API_KEY>")
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 27})

    await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data=dict(REQUEST),
        litellm_params={"model": "bedrock_mantle/anthropic.claude-opus-5-5", "aws_region_name": "us-east-1"},
        resolved_model="anthropic.claude-opus-5-5",
        client=_client(mantle),
    )

    posted: Final = mantle.only_request()
    assert str(posted.url) == MANTLE_COUNT_URL
    assert posted.headers["Authorization"] == "Bearer <BEDROCK_MANTLE_API_KEY>"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_ambient_mantle_settings")
async def test_bedrock_deployments_mantle_count_keeps_the_public_host_and_its_sigv4_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", "<BEDROCK_MANTLE_API_KEY>")
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 27})

    await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data=dict(REQUEST),
        litellm_params={
            **LITELLM_PARAMS,
            "model": "bedrock/us.anthropic.claude-opus-5-5",
            "api_base": "https://bedrock-runtime.us-east-1.amazonaws.com",
        },
        resolved_model="anthropic.claude-opus-5-5",
        client=_client(mantle),
    )

    posted: Final = mantle.only_request()
    assert str(posted.url) == MANTLE_COUNT_URL
    assert "/us-east-1/bedrock/aws4_request" in posted.headers["Authorization"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_ambient_mantle_settings")
@pytest.mark.parametrize(
    ("deployment", "expected_workspace"),
    [
        (
            {"model": "bedrock_mantle/anthropic.claude-opus-5-5", "aws_bedrock_project_id": "proj_abc123def456"},
            "proj_abc123def456",
        ),
        ({"model": "bedrock_mantle/anthropic.claude-opus-5-5"}, None),
        (
            {"model": "bedrock/mantle/anthropic.claude-opus-5-5", "aws_bedrock_project_id": "proj_abc123def456"},
            "proj_abc123def456",
        ),
        ({"model": "bedrock/us.anthropic.claude-opus-5-5", "aws_bedrock_project_id": "proj_abc123def456"}, None),
    ],
    ids=["bedrock-mantle-project-set", "bedrock-mantle-no-project", "bedrock-mantle-route", "bedrock-runtime-claude"],
)
async def test_a_mantle_count_runs_in_the_workspace_its_deployments_inference_uses(
    deployment: dict[str, str], expected_workspace: str | None
) -> None:
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 27})

    await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data=dict(REQUEST),
        litellm_params={**_DEPLOYMENT_CREDENTIALS, "aws_region_name": "us-east-1", **deployment},
        resolved_model="anthropic.claude-opus-5-5",
        client=_client(mantle),
    )

    assert mantle.only_request().headers.get("anthropic-workspace-id") == expected_workspace


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_ambient_mantle_settings")
@pytest.mark.parametrize(
    ("timeout_params", "expected_read_timeout"),
    [
        ({}, 30.0),
        ({"timeout": 20}, 20.0),
        ({"timeout": 6000}, 30.0),
        ({"timeout": httpx.Timeout(None, connect=5.0)}, 30.0),
        ({"timeout": httpx.Timeout(6000.0, connect=5.0)}, 30.0),
        ({"timeout": httpx.Timeout(10.0, connect=5.0)}, 10.0),
    ],
    ids=[
        "no-deployment-timeout",
        "shorter-deployment-timeout",
        "proxy-default-timeout",
        "structured-timeout-without-read-limit",
        "structured-timeout-with-long-read",
        "structured-timeout-with-short-read",
    ],
)
async def test_a_bedrock_mantle_count_waits_the_deployment_timeout_up_to_30_seconds(
    timeout_params: dict[str, object], expected_read_timeout: float
) -> None:
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 27})

    await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data=dict(REQUEST),
        litellm_params={**LITELLM_PARAMS, "model": "bedrock_mantle/anthropic.claude-opus-5-5", **timeout_params},
        resolved_model="anthropic.claude-opus-5-5",
        client=_client(mantle),
    )

    assert mantle.only_request().extensions["timeout"]["read"] == expected_read_timeout


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_model",
    ["bedrock/mantle/anthropic.claude-opus-5-5", "bedrock/us.anthropic.claude-opus-5-5"],
    ids=["bedrock-mantle-route", "bedrock-runtime-claude"],
)
async def test_a_bedrock_deployments_mantle_count_waits_30_seconds_whatever_its_timeout(deployment_model: str) -> None:
    mantle: Final = _MantleEndpoint(200, {"input_tokens": 27})

    await BedrockMantleCountTokensHandler().handle_count_tokens_request(
        request_data=dict(REQUEST),
        litellm_params={**LITELLM_PARAMS, "model": deployment_model, "timeout": 5},
        resolved_model="anthropic.claude-opus-5-5",
        client=_client(mantle),
    )

    assert mantle.only_request().extensions["timeout"]["read"] == 30.0
