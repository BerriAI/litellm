import base64
import copy
import logging
import os
import shlex
import sys
from collections.abc import Callable, Mapping
from itertools import chain
from copy import deepcopy
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest
from pydantic import JsonValue, TypeAdapter

import litellm
from litellm._logging import LevelRoutingStreamHandler
from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
    AmazonAnthropicClaudeConfig,
)
from litellm.llms.bedrock.count_tokens.bedrock_token_counter import BedrockTokenCounter
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.anthropic.count_tokens.transformation import max_output_tokens
from litellm.types.llms.anthropic import (
    ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
    ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER,
)
from litellm.types.utils import (
    ChatCompletionMessageToolCall,
    CountContextManagement,
    Function,
    TokenCountMessagesFormat,
)

RUNTIME_HOST: Final = "bedrock-runtime.us-east-1.amazonaws.com"
MANTLE_HOST: Final = "bedrock-mantle.us-east-1.api.aws"
PRIVATE_RUNTIME_HOST: Final = "vpce-0a1b2c3d.bedrock-runtime.us-east-1.vpce.amazonaws.com"
PRIVATE_MANTLE_HOST: Final = "vpce-0a1b2c3d.bedrock-mantle.us-east-1.vpce.amazonaws.com"
UNSUPPORTED: Final = {"message": "The provided model doesn't support counting tokens."}
DEPLOYMENT: Final = {
    "litellm_params": {
        "aws_access_key_id": "AKIATESTACCESSKEY",
        "aws_secret_access_key": "test-secret",
        "aws_region_name": "us-east-1",
    }
}
MESSAGES: Final = [{"role": "user", "content": "The quick brown fox jumps over the lazy dog."}]
_JSON_BODY: Final = TypeAdapter(dict[str, JsonValue])


class _Bedrock:
    def __init__(self, runtime: tuple[int, Mapping[str, object]], mantle: tuple[int, Mapping[str, object]]) -> None:
        self.runtime: Final = runtime
        self.mantle: Final = mantle
        self.requests: tuple[httpx.Request, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        status_code, body = self.mantle if request.url.path.endswith("/messages/count_tokens") else self.runtime
        return httpx.Response(status_code, json=dict(body), request=request)

    def posted_hosts(self) -> tuple[str, ...]:
        return tuple(request.url.host for request in self.requests)


def _counter(bedrock: _Bedrock) -> BedrockTokenCounter:
    return BedrockTokenCounter(client=AsyncHTTPHandler(transport=httpx.MockTransport(bedrock)))


@pytest.fixture(autouse=True)
def _sigv4_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)


@pytest.mark.asyncio
async def test_claude_model_bedrock_runtime_cannot_count_is_counted_on_mantle() -> None:
    bedrock: Final = _Bedrock(runtime=(400, UNSUPPORTED), mantle=(200, {"input_tokens": 2177}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="global.anthropic.claude-opus-4-8",
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-4-8",
        system="You are a terse assistant.",
    )

    assert result is not None
    assert result.error is False
    assert result.total_tokens == 2177
    assert result.tokenizer_type == "bedrock_mantle_api"
    assert result.original_response == {"input_tokens": 2177}
    assert bedrock.posted_hosts() == (RUNTIME_HOST, MANTLE_HOST)
    mantle_body: Final = _JSON_BODY.validate_json(bedrock.requests[1].content)
    assert mantle_body["model"] == "anthropic.claude-opus-4-8"
    assert mantle_body["system"] == "You are a terse assistant."


@pytest.mark.asyncio
async def test_claude_model_message_without_content_is_rejected_without_calling_runtime_or_mantle() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 1353}), mantle=(200, {"input_tokens": 1336}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="global.anthropic.claude-opus-4-8",
        messages=[{"role": "user"}],
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-4-8",
    )

    assert result is not None
    assert (result.error, result.status_code, result.error_message, result.rejected_before_provider_call) == (
        True,
        400,
        "Message 0 must have a 'content' field",
        True,
    )
    assert bedrock.posted_hosts() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "problem"),
    [
        ({"role": "user"}, "Message 0 must have a 'content' field"),
        ({"content": "hi"}, "Message 0 must have a 'role' field"),
    ],
)
async def test_mantle_counted_model_rejects_a_malformed_message_without_calling_mantle(
    message: dict[str, str], problem: str
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 1353}), mantle=(200, {"input_tokens": 1336}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="bedrock_mantle/anthropic.claude-opus-5-5",
        messages=[message],
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-5-5",
    )

    assert result is not None
    assert (result.error, result.status_code, result.error_message, result.rejected_before_provider_call) == (
        True,
        400,
        problem,
        True,
    )
    assert bedrock.posted_hosts() == ()


@pytest.mark.asyncio
async def test_bedrock_runtime_count_is_kept_when_it_answers() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 1353}), mantle=(200, {"input_tokens": 1336}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="global.anthropic.claude-sonnet-4-6",
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-sonnet-4-6",
    )

    assert result is not None
    assert result.total_tokens == 1353
    assert result.tokenizer_type == "bedrock_api"
    assert bedrock.posted_hosts() == (RUNTIME_HOST,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_to_use", "runtime", "expected_hosts", "expected_tokens"),
    (
        ("us.anthropic.claude-sonnet-4-6", (200, {"inputTokens": 1353}), (RUNTIME_HOST,), 1353),
        ("us.anthropic.claude-opus-5-5", (400, UNSUPPORTED), (RUNTIME_HOST, MANTLE_HOST), 2177),
    ),
)
async def test_deployment_with_an_empty_api_base_counts_on_the_default_runtime_host(
    model_to_use: str,
    runtime: tuple[int, Mapping[str, object]],
    expected_hosts: tuple[str, ...],
    expected_tokens: int,
) -> None:
    bedrock: Final = _Bedrock(runtime=runtime, mantle=(200, {"input_tokens": 2177}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=MESSAGES,
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], "api_base": ""}},
        request_model=model_to_use,
    )

    assert result is not None
    assert result.error is False
    assert result.total_tokens == expected_tokens
    assert bedrock.posted_hosts() == expected_hosts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_to_use", "runtime"),
    (
        ("global.anthropic.claude-opus-4-8", (401, {"Message": "not authorized to perform: bedrock:CountTokens"})),
        ("global.anthropic.claude-opus-4-8", (403, {"Message": "not authorized to perform: bedrock:CountTokens"})),
        ("amazon.nova-pro-v1:0", (400, UNSUPPORTED)),
        ("amazon.nova-pro-v1:0", (404, UNSUPPORTED)),
    ),
)
async def test_other_bedrock_runtime_failures_are_not_retried_on_mantle(
    model_to_use: str, runtime: tuple[int, Mapping[str, object]]
) -> None:
    bedrock: Final = _Bedrock(runtime=runtime, mantle=(200, {"input_tokens": 2177}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model=model_to_use,
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == runtime[0]
    assert result.tokenizer_type == "bedrock_api"
    assert bedrock.posted_hosts() == (RUNTIME_HOST,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "runtime", "stream"),
    (
        (MESSAGES, (400, UNSUPPORTED), "stdout"),
        (MESSAGES, (429, {"message": "Too many requests, please wait before trying again."}), "stdout"),
        ([{"role": "user"}], (200, {"inputTokens": 12}), "stdout"),
        (MESSAGES, (400, {"message": "The provided model identifier is invalid."}), "stderr"),
        (MESSAGES, (403, {"message": "The security token included in the request is invalid."}), "stderr"),
        (MESSAGES, (500, {"message": "The count failed."}), "stderr"),
    ),
)
async def test_bedrock_count_failure_warning_goes_to_stdout_only_when_the_caller_caused_it(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    messages: list[dict[str, str]],
    runtime: tuple[int, Mapping[str, object]],
    stream: str,
) -> None:
    bedrock: Final = _Bedrock(runtime=runtime, mantle=(200, {"input_tokens": 2177}))

    with caplog.at_level(logging.WARNING):
        result: Final = await _counter(bedrock).count_tokens(
            model_to_use="amazon.nova-pro-v1:0",
            messages=messages,
            contents=None,
            deployment=DEPLOYMENT,
            request_model="amazon.nova-pro-v1:0",
        )

    assert result is not None and result.error is True
    warnings: Final = _count_failure_warnings(caplog)
    assert [(record.name, record.levelno) for record in warnings] == [("LiteLLM", logging.WARNING)]
    assert _default_handler_stream(warnings[0], capsys) == stream


def _count_failure_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if "CountTokens API error" in record.getMessage()]


def _default_handler_stream(record: logging.LogRecord, capsys: pytest.CaptureFixture[str]) -> str:
    _ = capsys.readouterr()
    routing: Final = LevelRoutingStreamHandler()
    routing.setFormatter(logging.Formatter("%(message)s"))
    routing.emit(record)
    written: Final = capsys.readouterr()
    line: Final = f"{record.getMessage()}\n"
    return {(line, ""): "stdout", ("", line): "stderr"}.get((written.out, written.err), "both or neither")


@pytest.mark.asyncio
@pytest.mark.parametrize("messages_format", ("anthropic", "openai"))
@pytest.mark.parametrize(
    ("model_to_use", "runtime"),
    (
        ("us.anthropic.claude-sonnet-4-6", (200, {"inputTokens": 36})),
        ("us.anthropic.claude-opus-5-5", (400, UNSUPPORTED)),
    ),
)
async def test_claude_count_sends_a_history_echoing_a_fallback_block_as_the_history_without_it(
    model_to_use: str, runtime: tuple[int, Mapping[str, object]], messages_format: TokenCountMessagesFormat
) -> None:
    fallback_block: Final = {
        "type": "fallback",
        "from": {"model": "claude-opus-5-5"},
        "to": {"model": "claude-haiku-5-5"},
        "trigger": {"type": "refusal", "category": "cyber"},
    }
    reply: Final = ({"type": "text", "text": "Hello"}, {"type": "text", "text": "there"})
    echoed_bedrock: Final = _Bedrock(runtime=runtime, mantle=(200, {"input_tokens": 20}))
    plain_bedrock: Final = _Bedrock(runtime=runtime, mantle=(200, {"input_tokens": 20}))

    echoed: Final = await _counter(echoed_bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [reply[0], fallback_block, reply[1]]},
            {"role": "user", "content": "thanks"},
        ],
        contents=None,
        deployment=DEPLOYMENT,
        request_model=model_to_use,
        messages_format=messages_format,
    )
    plain: Final = await _counter(plain_bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": list(reply)},
            {"role": "user", "content": "thanks"},
        ],
        contents=None,
        deployment=DEPLOYMENT,
        request_model=model_to_use,
        messages_format=messages_format,
    )

    assert echoed is not None and plain is not None
    assert (echoed.error, plain.error) == (False, False)
    assert echoed.total_tokens == plain.total_tokens
    assert [request.content for request in echoed_bedrock.requests] == [
        request.content for request in plain_bedrock.requests
    ]


@pytest.mark.asyncio
async def test_runtime_count_sends_a_response_tool_call_object_the_way_it_sends_its_dict() -> None:
    tool_call: Final = ChatCompletionMessageToolCall(
        id="call_1", type="function", function=Function(name="get_weather", arguments="{}")
    )
    object_bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 12}), mantle=(200, {"input_tokens": 20}))
    dict_bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 12}), mantle=(200, {"input_tokens": 20}))

    counts: Final = [
        await _counter(bedrock).count_tokens(
            model_to_use="amazon.nova-pro-v1:0",
            messages=[
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
            ],
            contents=None,
            deployment=DEPLOYMENT,
            request_model="amazon.nova-pro-v1:0",
            messages_format="openai",
        )
        for bedrock, call in ((object_bedrock, tool_call), (dict_bedrock, tool_call.model_dump()))
    ]

    assert [(count.error, count.total_tokens) for count in counts if count is not None] == [(False, 12), (False, 12)]
    assert [request.content for request in object_bedrock.requests] == [
        request.content for request in dict_bedrock.requests
    ]


@pytest.mark.asyncio
async def test_mantle_failure_is_reported_with_its_status() -> None:
    bedrock: Final = _Bedrock(
        runtime=(404, UNSUPPORTED),
        mantle=(404, {"type": "error", "error": {"type": "not_found_error", "message": "does not exist"}}),
    )

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="global.anthropic.claude-sonnet-5-5",
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-sonnet-5-5",
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 404
    assert result.tokenizer_type == "bedrock_mantle_api"
    assert "does not exist" in (result.error_message or "")
    assert bedrock.posted_hosts() == (RUNTIME_HOST, MANTLE_HOST)


@pytest.fixture
def _no_aws_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config: Final = tmp_path / "aws-config"
    config.write_text(
        "[profile litellm-test-sso-never-logged-in]\n"
        "sso_start_url = https://litellm-test-never-logged-in.awsapps.com/start\n"
        "sso_region = us-east-1\n"
        "sso_account_id = 123456789012\n"
        "sso_role_name = litellm-test\n"
        "[profile litellm-test-failing-credential-process]\n"
        f"credential_process = {shlex.quote(sys.executable)} -c \"import sys; sys.exit('credential helper timed out')\"\n"
    )
    credentials: Final = tmp_path / "aws-credentials"
    credentials.write_text("")
    for name in tuple(name for name in os.environ if name.startswith("AWS_")):
        monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(credentials))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_aws_credentials")
@pytest.mark.parametrize(
    ("credentials", "environment", "fix"),
    (
        ({}, {}, "On EC2, check that the instance has a role"),
        ({"aws_profile_name": "litellm-test-missing-profile"}, {}, "set aws_profile_name to one that exists"),
        ({}, {"AWS_ACCESS_KEY_ID": "AKIATESTACCESSKEY"}, "Give the deployment aws_access_key_id and aws_secret"),
        ({"aws_profile_name": "litellm-test-sso-never-logged-in"}, {}, "Run `aws sso login`"),
        (
            {"aws_role_name": "arn:aws:iam::123456789012:role/litellm-test", "aws_session_name": "litellm-test"},
            {},
            "aws_role_name needs one of these to assume the role from",
        ),
    ),
    ids=(
        "none",
        "unknown-profile",
        "access-key-without-secret",
        "sso-never-logged-in",
        "role-without-base-credentials",
    ),
)
@pytest.mark.parametrize(
    "model_to_use",
    ("global.anthropic.claude-sonnet-5-5", "bedrock_mantle/anthropic.claude-opus-5-5"),
    ids=("runtime", "mantle"),
)
async def test_count_without_usable_aws_credentials_is_a_401_rejected_before_calling_bedrock(
    monkeypatch: pytest.MonkeyPatch,
    model_to_use: str,
    credentials: dict[str, str],
    environment: dict[str, str],
    fix: str,
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 1353}), mantle=(200, {"input_tokens": 1336}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=MESSAGES,
        contents=None,
        deployment={"litellm_params": {"aws_region_name": "us-east-1", **credentials}},
        request_model="claude-sonnet-5-5",
    )

    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 401, True)
    assert (result.error_message or "").startswith(
        "No usable AWS credentials are set, so Bedrock can't count tokens"
    ), result.error_message
    assert fix in (result.error_message or ""), result.error_message
    assert bedrock.posted_hosts() == ()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_aws_credentials")
@pytest.mark.parametrize(
    "model_to_use",
    ("global.anthropic.claude-sonnet-5-5", "bedrock_mantle/anthropic.claude-opus-5-5"),
    ids=("runtime", "mantle"),
)
async def test_count_without_usable_aws_credentials_warns_on_stderr_as_an_operator_fault(
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    model_to_use: str,
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 1353}), mantle=(200, {"input_tokens": 1336}))

    with caplog.at_level(logging.WARNING):
        result: Final = await _counter(bedrock).count_tokens(
            model_to_use=model_to_use,
            messages=MESSAGES,
            contents=None,
            deployment={"litellm_params": {"aws_region_name": "us-east-1"}},
            request_model="claude-sonnet-5-5",
        )

    assert result is not None and (result.status_code, result.rejected_before_provider_call) == (401, True)
    warnings: Final = _count_failure_warnings(caplog)
    assert [(record.name, record.levelno) for record in warnings] == [("LiteLLM", logging.WARNING)]
    assert _default_handler_stream(warnings[0], capsys) == "stderr"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_aws_credentials")
@pytest.mark.parametrize(
    "model_to_use",
    ("global.anthropic.claude-sonnet-5-5", "bedrock_mantle/anthropic.claude-opus-5-5"),
    ids=("runtime", "mantle"),
)
async def test_count_whose_web_identity_token_cannot_be_read_is_a_401_rejected_before_calling_bedrock(
    model_to_use: str,
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 1353}), mantle=(200, {"input_tokens": 1336}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=MESSAGES,
        contents=None,
        deployment={
            "litellm_params": {
                "aws_region_name": "us-east-1",
                "aws_role_name": "arn:aws:iam::123456789012:role/litellm-test",
                "aws_session_name": "litellm-test",
                "aws_web_identity_token": "litellm-test-unset-oidc-token",
            }
        },
        request_model="claude-sonnet-5-5",
    )

    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 401, True)
    assert result.error_message == "OIDC token could not be retrieved from secret manager."
    assert bedrock.posted_hosts() == ()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_aws_credentials")
@pytest.mark.parametrize(
    ("credentials", "status_code", "message", "rejected_before_provider_call"),
    (
        (
            {"aws_profile_name": "litellm-test-failing-credential-process"},
            500,
            "credential helper timed out",
            False,
        ),
        (
            {
                "aws_role_name": "arn:aws:iam::123456789012:role/litellm-test",
                "aws_session_name": "litellm-test",
                "aws_web_identity_token": "os.environ/LITELLM_TEST_OIDC_TOKEN",
            },
            400,
            "Invalid web identity token reference.",
            True,
        ),
    ),
    ids=("credential-process-failed", "web-identity-token-names-an-env-var"),
)
@pytest.mark.parametrize(
    "model_to_use",
    ("global.anthropic.claude-sonnet-5-5", "bedrock_mantle/anthropic.claude-opus-5-5"),
    ids=("runtime", "mantle"),
)
async def test_count_whose_credentials_fail_for_another_reason_keeps_that_failures_status(
    model_to_use: str,
    credentials: dict[str, str],
    status_code: int,
    message: str,
    rejected_before_provider_call: bool,
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 1353}), mantle=(200, {"input_tokens": 1336}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=MESSAGES,
        contents=None,
        deployment={"litellm_params": {"aws_region_name": "us-east-1", **credentials}},
        request_model="claude-sonnet-5-5",
    )

    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (
        True,
        status_code,
        rejected_before_provider_call,
    )
    assert message in (result.error_message or ""), result.error_message
    assert "No usable AWS credentials" not in (result.error_message or ""), result.error_message
    assert bedrock.posted_hosts() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_to_use", ("amazon.nova-pro-v1:0", "bedrock_mantle/anthropic.claude-opus-5-5"), ids=("runtime", "mantle")
)
async def test_count_that_cannot_reach_bedrock_is_not_reported_as_missing_credentials(model_to_use: str) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    counter: Final = BedrockTokenCounter(client=AsyncHTTPHandler(transport=httpx.MockTransport(unreachable)))

    result: Final = await counter.count_tokens(
        model_to_use=model_to_use,
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model=model_to_use,
    )

    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 500, False)
    assert "AWS credentials" not in (result.error_message or ""), result.error_message


@pytest.mark.asyncio
async def test_runtime_rejection_of_an_edit_stands_when_mantle_does_not_serve_the_model() -> None:
    rejection: Final = "'claude-haiku-4-5-20251001' does not support the 'compact_20260112' context management strategy"
    bedrock: Final = _Bedrock(
        runtime=(400, {"message": rejection}),
        mantle=(404, {"type": "error", "error": {"type": "not_found_error", "message": "does not exist"}}),
    )

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-haiku-4-5",
        context_management=CountContextManagement(
            spec={"edits": [{"type": "compact_20260112"}]}, drop_invalid_edits=False
        ),
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 400
    assert result.tokenizer_type == "bedrock_api"
    assert rejection in (result.error_message or "")
    assert bedrock.posted_hosts() == (RUNTIME_HOST, MANTLE_HOST)


@pytest.mark.asyncio
async def test_runtime_rejection_of_a_counted_thinking_field_stands_when_mantle_does_not_serve_the_model() -> None:
    rejection: Final = "thinking.enabled.budget_tokens: Input should be greater than or equal to 1024"
    bedrock: Final = _Bedrock(
        runtime=(400, {"message": rejection}),
        mantle=(404, {"type": "error", "error": {"type": "not_found_error", "message": "does not exist"}}),
    )

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=_SONNET_4_6,
        messages=MESSAGES,
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], "model": f"bedrock/converse/{_SONNET_4_6}"}},
        request_model=_SONNET_4_6,
        count_options={"thinking": {"type": "enabled", "budget_tokens": 1024}},
    )

    assert result is not None
    assert (result.error, result.status_code) == (True, 400)
    assert rejection in (result.error_message or "")
    assert bedrock.posted_hosts() == (RUNTIME_HOST, MANTLE_HOST)


@pytest.mark.asyncio
async def test_runtime_400_without_an_edit_still_reports_the_mantle_failure() -> None:
    bedrock: Final = _Bedrock(
        runtime=(400, {"message": "The provided model identifier is invalid."}),
        mantle=(404, {"type": "error", "error": {"type": "not_found_error", "message": "does not exist"}}),
    )

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-haiku-4-5",
    )

    assert result is not None
    assert result.status_code == 404
    assert result.tokenizer_type == "bedrock_mantle_api"
    assert "does not exist" in (result.error_message or "")
    assert bedrock.posted_hosts() == (RUNTIME_HOST, MANTLE_HOST)


@pytest.mark.asyncio
async def test_plain_text_history_with_an_edit_is_counted_through_invoke_carrying_the_edit() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 57}), mantle=(200, {"input_tokens": 1}))
    spec: Final[dict[str, JsonValue]] = {"edits": [{"type": "clear_tool_uses_20250919"}]}

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="global.anthropic.claude-opus-4-8",
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-4-8",
        context_management=CountContextManagement(spec=spec, drop_invalid_edits=False),
    )

    assert result is not None
    assert result.total_tokens == 57
    assert bedrock.posted_hosts() == (RUNTIME_HOST,)
    invoke_body: Final = _invoke_body(bedrock.requests[0])
    assert invoke_body["context_management"] == spec
    assert invoke_body["anthropic_beta"] == ["context-management-2025-06-27"]


@pytest.mark.asyncio
async def test_an_empty_string_turn_with_an_edit_is_sent_as_an_empty_string_not_an_empty_text_block() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 16}), mantle=(200, {"input_tokens": 1}))
    spec: Final[dict[str, JsonValue]] = {"edits": [{"type": "clear_tool_uses_20250919"}]}

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="global.anthropic.claude-opus-4-8",
        messages=[
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "third question here"},
        ],
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-4-8",
        context_management=CountContextManagement(spec=spec, drop_invalid_edits=False),
    )

    assert result is not None
    assert result.total_tokens == 16
    assert _invoke_body(bedrock.requests[0])["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "first"}]},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [{"type": "text", "text": "third question here"}]},
    ]


@pytest.mark.asyncio
async def test_claude_runtime_404_retries_with_system_and_tools_on_mantle() -> None:
    bedrock: Final = _Bedrock(runtime=(404, UNSUPPORTED), mantle=(200, {"input_tokens": 2177}))
    tools: Final = [
        {
            "name": "lookup",
            "description": "Find a record",
            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
        }
    ]

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="global.anthropic.claude-opus-4-8",
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-4-8",
        system="You are a terse assistant.",
        tools=tools,
    )

    assert result is not None
    assert result.error is False
    assert result.total_tokens == 2177
    assert bedrock.posted_hosts() == (RUNTIME_HOST, MANTLE_HOST)
    mantle_body: Final = _JSON_BODY.validate_json(bedrock.requests[1].content)
    assert mantle_body == {
        "model": "anthropic.claude-opus-4-8",
        "messages": MESSAGES,
        "system": "You are a terse assistant.",
        "tools": tools,
    }


def _invoke_body(request: httpx.Request) -> dict[str, JsonValue]:
    invoke_model: Final = _JSON_BODY.validate_json(request.content)["input"]
    assert isinstance(invoke_model, dict)
    encoded: Final = invoke_model["invokeModel"]
    assert isinstance(encoded, dict) and isinstance(encoded["body"], str)
    return _JSON_BODY.validate_json(base64.b64decode(encoded["body"]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chat_params",
    [
        {"tool_choice": "required"},
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "city",
                    "schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        },
        {"reasoning_effort": "low"},
    ],
)
async def test_runtime_count_leaves_out_the_options_only_mantle_counts(chat_params: dict[str, JsonValue]) -> None:
    runtime_counts: Final = _Bedrock(runtime=(200, {"inputTokens": 412}), mantle=(200, {"input_tokens": 2177}))
    mantle_counts: Final = _Bedrock(runtime=(404, UNSUPPORTED), mantle=(200, {"input_tokens": 2177}))
    request: Final = {
        "model_to_use": "global.anthropic.claude-opus-4-8",
        "messages": [{"role": "user", "content": "Weather in SF?"}],
        "contents": None,
        "deployment": DEPLOYMENT,
        "request_model": "claude-opus-4-8",
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        "messages_format": "openai",
        "chat_params": chat_params,
    }

    await _counter(runtime_counts).count_tokens(**request)
    await _counter(mantle_counts).count_tokens(**request)

    assert runtime_counts.posted_hosts() == (RUNTIME_HOST,)
    assert mantle_counts.posted_hosts() == (RUNTIME_HOST, MANTLE_HOST)
    options: Final = ("thinking", "tool_choice", "output_config")
    invoke_body: Final = _invoke_body(runtime_counts.requests[0])
    mantle_body: Final = _JSON_BODY.validate_json(mantle_counts.requests[1].content)
    assert [name for name in options if name in invoke_body] == []
    assert [name for name in options if name in mantle_body] != []
    assert {name: mantle_body[name] for name in ("messages", "tools")} == {
        name: invoke_body[name] for name in ("messages", "tools")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_to_use", "runtime", "posted_hosts"),
    (
        ("bedrock_mantle/anthropic.claude-opus-5-5", (200, {"inputTokens": 1}), (MANTLE_HOST,)),
        ("us.anthropic.claude-opus-5-5", (400, UNSUPPORTED), (RUNTIME_HOST, MANTLE_HOST)),
    ),
)
async def test_messages_count_options_reach_the_mantle_count(
    model_to_use: str, runtime: tuple[int, Mapping[str, object]], posted_hosts: tuple[str, ...]
) -> None:
    bedrock: Final = _Bedrock(runtime=runtime, mantle=(200, {"input_tokens": 433}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-5-5",
        tools=[{"name": "get_weather", "input_schema": {"type": "object"}}],
        count_options={"tool_choice": {"type": "any"}},
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 433)
    assert bedrock.posted_hosts() == posted_hosts
    assert _JSON_BODY.validate_json(bedrock.requests[-1].content)["tool_choice"] == {"type": "any"}


@pytest.mark.asyncio
async def test_claude_chat_tool_use_is_counted_in_the_shape_claude_inference_sends() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 412}), mantle=(200, {"input_tokens": 2177}))
    schema: Final = {"type": "object", "properties": {"city": {"type": "string"}}}

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="global.anthropic.claude-opus-4-8",
        messages=[
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ],
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-4-8",
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": schema}}],
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 412)
    assert bedrock.posted_hosts() == (RUNTIME_HOST,)
    body: Final = _invoke_body(bedrock.requests[0])
    assert body["tools"] == [{"name": "get_weather", "input_schema": schema, "type": "custom"}]
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Weather in SF?"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool",
    (
        {"type": "mcp", "server_label": "wiki", "server_url": "https://mcp.example/mcp"},
        {"type": "computer_use_preview", "display_width": 1024, "display_height": 768, "environment": "browser"},
    ),
    ids=("mcp", "computer_use_preview"),
)
async def test_claude_count_rejects_a_lone_responses_tool_without_calling_bedrock(tool: dict[str, JsonValue]) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 412}), mantle=(200, {"input_tokens": 2177}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="global.anthropic.claude-opus-4-8",
        messages=[{"role": "user", "content": "Ask the wiki"}],
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-4-8",
        tools=[tool],
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)
    assert bedrock.posted_hosts() == ()


def _deployment(model: str) -> dict[str, JsonValue]:
    return {"litellm_params": {**DEPLOYMENT["litellm_params"], "model": model}}


_CONTENTLESS_TURN: Final = ({"role": "user"}, {"role": "user", "content": None})


@pytest.mark.asyncio
async def test_claude_count_without_a_deployment_model_rejects_a_chat_message_without_a_content_key() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 412}), mantle=(200, {"input_tokens": 2177}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-opus-5-5",
        messages=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}, {"role": "user"}],
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)
    assert result.error_message == "Message 2 must have a 'content' field"
    assert bedrock.posted_hosts() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("message", _CONTENTLESS_TURN)
async def test_claude_invoke_count_sends_a_chat_message_without_content_as_chat_inference_sends_it(
    message: dict[str, JsonValue],
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 412}), mantle=(200, {"input_tokens": 2177}))
    messages: Final = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}, message]
    inference: Final = AmazonAnthropicClaudeConfig().transform_request(
        model="us.anthropic.claude-opus-5-5",
        messages=deepcopy(messages),
        optional_params={},
        litellm_params={},
        headers={},
    )

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-opus-5-5",
        messages=messages,
        contents=None,
        deployment=_deployment("bedrock/invoke/us.anthropic.claude-opus-5-5"),
        request_model="claude-opus-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 412)
    assert bedrock.posted_hosts() == (RUNTIME_HOST,)
    assert _invoke_body(bedrock.requests[0])["messages"] == inference["messages"]


_TOOL_CALL: Final = {
    "role": "assistant",
    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
}


_WEATHER_TOOL: Final = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "tools"),
    (
        (
            [
                {"role": "user", "content": "Weather in SF?"},
                _TOOL_CALL,
                {"role": "tool", "tool_call_id": "call_1", "content": None},
            ],
            None,
        ),
        (
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "name": "bob", "content": None},
            ],
            None,
        ),
        ([{"role": "system", "content": None}, {"role": "user", "content": "Hi"}], None),
        ([{"role": "user", "content": None}, {"role": "user", "content": "Hi"}], None),
        ([{"role": "user"}, {"role": "user", "content": "Weather in SF?"}], [_WEATHER_TOOL]),
    ),
    ids=(
        "null-content-tool-result",
        "null-content-named-user-turn",
        "null-content-system-turn",
        "null-content-user-turn",
        "contentless-user-turn-with-chat-tools",
    ),
)
async def test_claude_converse_count_sends_a_null_content_message_converse_inference_serves(
    messages: list[dict[str, JsonValue]], tools: list[dict[str, JsonValue]] | None
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 412}), mantle=(200, {"input_tokens": 2177}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-opus-5-5",
        messages=messages,
        contents=None,
        deployment=_deployment("bedrock/us.anthropic.claude-opus-5-5"),
        request_model="claude-opus-5-5",
        tools=tools,
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 412)
    assert bedrock.posted_hosts() == (RUNTIME_HOST,)


@pytest.mark.asyncio
async def test_claude_count_sends_a_chat_tool_call_turn_sent_without_a_content_key() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 412}), mantle=(200, {"input_tokens": 2177}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-opus-5-5",
        messages=[
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ],
        contents=None,
        deployment=_deployment("bedrock/us.anthropic.claude-opus-5-5"),
        request_model="claude-opus-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 412)
    assert bedrock.posted_hosts() == (RUNTIME_HOST,)


_CLAUDE_REPLY: Final = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 3, "output_tokens": 1},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_model",
    ("bedrock/invoke/us.anthropic.claude-sonnet-5-5", "bedrock_mantle/us.anthropic.claude-sonnet-5-5"),
)
async def test_claude_count_sends_the_tool_search_tool_the_deployments_inference_sends(deployment_model: str) -> None:
    credentials: Final = DEPLOYMENT["litellm_params"]
    inference: Final = _Bedrock(runtime=(200, _CLAUDE_REPLY), mantle=(200, _CLAUDE_REPLY))
    await litellm.acompletion(
        model=deployment_model,
        messages=MESSAGES,
        tools=[{"type": "tool_search"}],
        max_tokens=8,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(inference)),
        **credentials,
    )
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 412}), mantle=(200, {"input_tokens": 2177}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="bedrock_mantle/us.anthropic.claude-opus-5-5",
        messages=MESSAGES,
        contents=None,
        deployment={"litellm_params": {**credentials, "model": deployment_model}},
        request_model="claude-sonnet-5-5",
        tools=[{"type": "tool_search"}],
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 2177)
    counted_tools: Final = _JSON_BODY.validate_json(bedrock.requests[0].content)["tools"]
    assert counted_tools == _JSON_BODY.validate_json(inference.requests[0].content)["tools"]


_CONVERSE_REPLY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "6"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 27, "outputTokens": 1, "totalTokens": 28},
}


def _texts(content: JsonValue) -> tuple[str, ...]:
    if isinstance(content, str):
        return (content,)
    blocks: Final = content if isinstance(content, list) else []
    return tuple(text for block in blocks if isinstance(block, dict) and isinstance(text := block.get("text"), str))


def _role_texts(message: JsonValue) -> tuple[tuple[JsonValue, str], ...]:
    if not isinstance(message, dict):
        return ()
    role: Final = message.get("role")
    return tuple((role, text) for text in _texts(message.get("content")))


def _counted_body(request: httpx.Request) -> Mapping[str, JsonValue]:
    counted_input: Final = _JSON_BODY.validate_json(request.content)["input"]
    assert isinstance(counted_input, dict)
    converse: Final = counted_input.get("converse")
    return converse if isinstance(converse, dict) else _invoke_body(request)


def _sent_texts(body: Mapping[str, JsonValue]) -> tuple[tuple[JsonValue, str], ...]:
    messages: Final = body["messages"]
    return tuple(chain.from_iterable(map(_role_texts, messages if isinstance(messages, list) else [])))


def _empty_turns(body: Mapping[str, JsonValue]) -> tuple[JsonValue, ...]:
    messages: Final = body["messages"]
    return tuple(
        message
        for message in (messages if isinstance(messages, list) else [])
        if isinstance(message, dict) and not message.get("content")
    )


def _sent_system_and_texts(body: Mapping[str, JsonValue]) -> tuple[tuple[JsonValue, str], ...]:
    return (*(("system prompt", text) for text in _texts(body.get("system"))), *_sent_texts(body))


_DROPPED: Final = (("user", "What is 2+2?"), ("user", "And 3+3?"))
_CONTINUED: Final = (("user", "What is 2+2?"), ("assistant", "Please continue."), ("user", "And 3+3?"))
_EMPTY_WITH_CACHE_CONTROL: Final = {"role": "assistant", "content": "", "cache_control": {"type": "ephemeral"}}
_ANSWER: Final = {"role": "assistant", "content": "Four."}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "between_users, modify_params, expected_sent",
    (
        (({"role": "assistant", "content": ""},), False, _DROPPED),
        (({"role": "assistant", "content": None},), False, _DROPPED),
        (({"role": "assistant", "content": []},), False, _DROPPED),
        (({"role": "assistant", "content": None},), True, _CONTINUED),
        (({"role": "assistant", "content": []},), True, _CONTINUED),
        (({"role": "assistant", "content": [{"type": "text", "text": ""}]},), False, _DROPPED),
        (
            (
                {
                    "role": "assistant",
                    "content": "",
                    "thinking_blocks": [{"type": "thinking", "thinking": "Adding.", "signature": "c2lnbmF0dXJl"}],
                },
            ),
            False,
            _DROPPED,
        ),
        (({"role": "assistant", "content": ""},), True, _CONTINUED),
        (({"role": "assistant", "content": [{"type": "text", "text": " "}]},), True, _CONTINUED),
        (({"role": "assistant", "content": ""},), None, _CONTINUED),
        (
            ({"role": "assistant", "content": "", "function_call": {"name": "add", "arguments": "{}"}},),
            True,
            _CONTINUED,
        ),
        ((_EMPTY_WITH_CACHE_CONTROL,), None, _DROPPED),
        ((_EMPTY_WITH_CACHE_CONTROL,), True, _CONTINUED),
        (
            (_ANSWER, _EMPTY_WITH_CACHE_CONTROL),
            True,
            (("user", "What is 2+2?"), ("assistant", "Four."), ("user", "And 3+3?")),
        ),
    ),
    ids=(
        "empty_string",
        "null_content",
        "empty_content_list",
        "modify_params_null_content",
        "modify_params_empty_content_list",
        "empty_text_block",
        "thinking_and_empty_string",
        "modify_params_empty_string",
        "modify_params_blank_text_block",
        "modify_params_null_empty_string",
        "modify_params_function_call_and_empty_string",
        "modify_params_null_empty_string_and_cache_control",
        "modify_params_empty_string_and_cache_control",
        "modify_params_empty_string_and_cache_control_after_an_answer",
    ),
)
async def test_claude_converse_count_sends_the_texts_converse_inference_sends(
    between_users: tuple[dict[str, JsonValue], ...],
    modify_params: bool | None,
    expected_sent: tuple[tuple[str, str], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    credentials: Final = DEPLOYMENT["litellm_params"]
    deployment_model: Final = "bedrock/us.anthropic.claude-haiku-5-5"
    messages: Final = [
        {"role": "user", "content": "What is 2+2?"},
        *between_users,
        {"role": "user", "content": "And 3+3?"},
    ]
    inference: Final = _Bedrock(runtime=(200, _CONVERSE_REPLY), mantle=(200, _CONVERSE_REPLY))
    await litellm.acompletion(
        model=deployment_model,
        messages=messages,
        max_tokens=8,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(inference)),
        **credentials,
    )
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-haiku-5-5",
        messages=messages,
        contents=None,
        deployment={"litellm_params": {**credentials, "model": deployment_model}},
        request_model="claude-haiku-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert result.error is False
    converse_sent: Final = _sent_texts(_JSON_BODY.validate_json(inference.requests[0].content))
    assert _sent_texts(_counted_body(bedrock.requests[0])) == converse_sent
    assert not _empty_turns(_counted_body(bedrock.requests[0]))
    assert converse_sent == expected_sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blank_turn",
    (
        {"role": "user", "content": []},
        {"role": "user", "content": None},
        {"role": "user", "content": ""},
        {"role": "user", "content": "   "},
        {"role": "user", "content": [{"type": "text", "text": ""}]},
        {"role": "user"},
    ),
    ids=("empty_list", "null", "empty_string", "spaces", "empty_text_block", "no_content_key"),
)
@pytest.mark.parametrize(
    "modify_params, continue_settings",
    (
        (False, {}),
        (True, {}),
        (None, {}),
        (False, {"user_continue_message": {"role": "user", "content": "Go on."}}),
    ),
    ids=("no_continue_setting", "modify_params", "modify_params_null", "user_continue_message"),
)
async def test_claude_converse_count_sends_the_blank_last_user_turn_converse_inference_sends(
    blank_turn: dict[str, JsonValue],
    modify_params: bool | None,
    continue_settings: dict[str, JsonValue],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    deployment_params: Final = {
        **DEPLOYMENT["litellm_params"],
        **continue_settings,
        "model": "bedrock/us.anthropic.claude-haiku-5-5",
    }
    messages: Final = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "Four."},
        blank_turn,
    ]
    inference: Final = _Bedrock(runtime=(200, _CONVERSE_REPLY), mantle=(200, _CONVERSE_REPLY))
    await litellm.acompletion(
        messages=copy.deepcopy(messages),
        max_tokens=8,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(inference)),
        **deployment_params,
    )
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-haiku-5-5",
        messages=copy.deepcopy(messages),
        contents=None,
        deployment={"litellm_params": deployment_params},
        request_model="claude-haiku-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert result.error is False
    converse_sent: Final = _sent_texts(_JSON_BODY.validate_json(inference.requests[0].content))
    assert converse_sent[:2] == (("user", "What is 2+2?"), ("assistant", "Four."))
    assert len(converse_sent) == 3
    assert _sent_texts(_counted_body(bedrock.requests[0])) == converse_sent


@pytest.mark.asyncio
async def test_claude_converse_count_under_modify_params_answers_for_a_text_block_without_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)
    credentials: Final = DEPLOYMENT["litellm_params"]
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-haiku-5-5",
        messages=[
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": [{"type": "text"}]},
            {"role": "user", "content": "And 3+3?"},
        ],
        contents=None,
        deployment={"litellm_params": {**credentials, "model": "bedrock/us.anthropic.claude-haiku-5-5"}},
        request_model="claude-haiku-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert result.error is False
    assert _sent_texts(_counted_body(bedrock.requests[0])) == _CONTINUED


def _add_call(call_id: str) -> dict[str, JsonValue]:
    return {"id": call_id, "type": "function", "function": {"name": "add", "arguments": "{}"}}


_ADD_TOOL: Final = {"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}


async def _converse_inference_and_count_bodies(
    messages: list[dict[str, JsonValue]],
    tools: list[dict[str, JsonValue]],
    model: str = "us.anthropic.claude-haiku-5-5",
    response_format: dict[str, JsonValue] | None = None,
    counted_model: str | None = None,
    continue_settings: dict[str, JsonValue] | None = None,
) -> tuple[Mapping[str, JsonValue], Mapping[str, JsonValue]]:
    credentials: Final = {**DEPLOYMENT["litellm_params"], **(continue_settings or {})}
    deployment_model: Final = f"bedrock/{model}"
    chat_params: Final = {"response_format": response_format} if response_format else {}
    inference: Final = _Bedrock(runtime=(200, _CONVERSE_REPLY), mantle=(200, _CONVERSE_REPLY))
    await litellm.acompletion(
        model=deployment_model,
        messages=copy.deepcopy(messages),
        max_tokens=8,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(inference)),
        **({"tools": tools} if tools else {}),
        **chat_params,
        **credentials,
    )
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=counted_model or model,
        messages=messages,
        contents=None,
        deployment={"litellm_params": {**credentials, "model": deployment_model}},
        request_model=model,
        tools=tools or None,
        messages_format="openai",
        chat_params=chat_params,
    )

    assert result is not None
    assert result.error is False
    assert not _empty_turns(_counted_body(bedrock.requests[0]))
    return _JSON_BODY.validate_json(inference.requests[0].content), _counted_body(bedrock.requests[0])


async def _converse_sent_and_counted(
    messages: list[dict[str, JsonValue]],
    tools: list[dict[str, JsonValue]],
    model: str = "us.anthropic.claude-haiku-5-5",
    response_format: dict[str, JsonValue] | None = None,
    counted_model: str | None = None,
    continue_settings: dict[str, JsonValue] | None = None,
) -> tuple[tuple[tuple[JsonValue, str], ...], tuple[tuple[JsonValue, str], ...]]:
    inference_body, counted_body = await _converse_inference_and_count_bodies(
        messages, tools, model, response_format, counted_model, continue_settings
    )
    return _sent_system_and_texts(inference_body), _sent_system_and_texts(counted_body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_turns, tools, expected_sent",
    (
        (
            (
                {"role": "assistant", "content": None, "tool_calls": [_add_call("call_1")]},
                {"role": "tool", "tool_call_id": "call_1", "content": "4"},
            ),
            [_ADD_TOOL],
            _CONTINUED,
        ),
        (
            (
                {"role": "assistant", "content": None, "tool_calls": [_add_call("call_1"), _add_call("call_2")]},
                {"role": "tool", "tool_call_id": "call_1", "content": "4"},
                {"role": "tool", "tool_call_id": "call_2", "content": "6"},
            ),
            [_ADD_TOOL],
            _CONTINUED,
        ),
        (
            (
                {"role": "assistant", "content": None, "tool_calls": [_add_call("call_1")]},
                {"role": "tool", "tool_call_id": "call_1", "content": "4"},
            ),
            [],
            (
                ("user", "What is 2+2?"),
                ("assistant", "[tool call call_1: add({})]"),
                ("user", "[tool result for call_1: 4]"),
                ("user", "And 3+3?"),
            ),
        ),
    ),
    ids=("tool_result_then_user", "parallel_tool_results_then_user", "tool_history_without_tools"),
)
async def test_claude_converse_count_under_modify_params_sends_tool_history_the_way_converse_inference_sends_it(
    tool_turns: tuple[dict[str, JsonValue], ...],
    tools: list[dict[str, JsonValue]],
    expected_sent: tuple[tuple[str, str], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)

    converse_sent, counted = await _converse_sent_and_counted(
        [{"role": "user", "content": "What is 2+2?"}, *tool_turns, {"role": "user", "content": "And 3+3?"}], tools
    )

    assert counted == converse_sent
    assert converse_sent == expected_sent


_QUESTION: Final = {"role": "user", "content": "What is 2+2?"}
_BE_BRIEF: Final = {"role": "system", "content": "Be brief."}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "messages, modify_params, expected_sent",
    (
        (
            [_QUESTION, _EMPTY_WITH_CACHE_CONTROL],
            True,
            (("user", "What is 2+2?"), ("assistant", "Please continue."), ("user", "Please continue.")),
        ),
        (
            [_EMPTY_WITH_CACHE_CONTROL, _QUESTION],
            True,
            (("user", "Please continue."), ("assistant", "Please continue."), ("user", "What is 2+2?")),
        ),
        (
            [_QUESTION, _ANSWER],
            True,
            (("user", "What is 2+2?"), ("assistant", "Four."), ("user", "Please continue.")),
        ),
        ([_QUESTION, _ANSWER], None, (("user", "What is 2+2?"), ("assistant", "Four."))),
        (
            [_BE_BRIEF, _ANSWER, _QUESTION],
            True,
            (
                ("system prompt", "Be brief."),
                ("user", "Please continue."),
                ("assistant", "Four."),
                ("user", "What is 2+2?"),
            ),
        ),
        ([_ANSWER], True, (("user", "Please continue."), ("assistant", "Four."), ("user", "Please continue."))),
        ([_BE_BRIEF], True, (("system prompt", "Be brief."), ("user", "Please continue."))),
        (
            [_QUESTION, {"role": "assistant", "content": "The answer is", "prefix": True}],
            True,
            (("user", "What is 2+2?"), ("assistant", "The answer is")),
        ),
    ),
    ids=(
        "final_empty_string_and_cache_control",
        "leading_empty_string_and_cache_control",
        "final_answer",
        "final_answer_under_null",
        "leading_answer_after_a_system_message",
        "only_an_answer",
        "only_a_system_message",
        "final_prefix",
    ),
)
async def test_claude_converse_count_sends_the_edge_user_turns_converse_inference_adds(
    messages: list[dict[str, JsonValue]],
    modify_params: bool | None,
    expected_sent: tuple[tuple[str, str], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    converse_sent, counted = await _converse_sent_and_counted(messages, [])

    assert counted == converse_sent
    assert converse_sent == expected_sent


_TOOL_ROUND: Final = (
    {"role": "assistant", "content": None, "tool_calls": [_add_call("call_1")]},
    {"role": "tool", "tool_call_id": "call_1", "content": "4"},
)
_FOLLOW_UP: Final = {"role": "user", "content": "And 3+3?"}


@pytest.mark.asyncio
@pytest.mark.parametrize("modify_params", (False, True))
@pytest.mark.parametrize(
    "messages",
    (
        [_BE_BRIEF, _QUESTION, *_TOOL_ROUND, _FOLLOW_UP],
        [{"role": "developer", "content": "Be brief."}, _QUESTION, *_TOOL_ROUND, _FOLLOW_UP],
        [_QUESTION, *_TOOL_ROUND, _BE_BRIEF, _FOLLOW_UP],
        [_QUESTION, *_TOOL_ROUND, _FOLLOW_UP, _BE_BRIEF],
        [_QUESTION, _BE_BRIEF, _EMPTY_WITH_CACHE_CONTROL],
        [_BE_BRIEF, _QUESTION],
    ),
    ids=(
        "leading_system_and_tool_history",
        "leading_developer_and_tool_history",
        "system_after_tool_history",
        "trailing_system_after_tool_history",
        "system_before_an_empty_assistant_turn",
        "leading_system",
    ),
)
async def test_claude_converse_count_sends_system_messages_where_converse_inference_sends_them(
    messages: list[dict[str, JsonValue]], modify_params: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    converse_sent, counted = await _converse_sent_and_counted(messages, [])

    assert counted == converse_sent
    assert "Be brief." in (text.strip() for _, text in converse_sent)


@pytest.mark.asyncio
async def test_claude_converse_count_keeps_tool_history_when_neutralizing_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)
    monkeypatch.setattr(litellm, "bedrock_neutralize_orphaned_tool_blocks", False)

    converse_sent, counted = await _converse_sent_and_counted([_QUESTION, *_TOOL_ROUND, _FOLLOW_UP], [])

    assert counted == converse_sent
    assert not any(text.startswith("[tool") for _, text in counted)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ("us.anthropic.claude-haiku-5-5", "us.anthropic.claude-opus-4-7"))
async def test_claude_converse_count_keeps_tool_history_the_response_format_tool_keeps(model: str) -> None:
    response_format: Final = {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": {"type": "object", "properties": {"n": {"type": "integer"}}}},
    }

    converse_sent, counted = await _converse_sent_and_counted(
        [_QUESTION, *_TOOL_ROUND, _FOLLOW_UP], [], model=model, response_format=response_format
    )

    assert counted == converse_sent


@pytest.mark.asyncio
async def test_claude_converse_count_decides_the_response_format_tool_by_the_deployment_model() -> None:
    response_format: Final = {
        "type": "json_schema",
        "json_schema": {"name": "answer", "schema": {"type": "object", "properties": {"n": {"type": "integer"}}}},
    }

    converse_sent, counted = await _converse_sent_and_counted(
        [_QUESTION, *_TOOL_ROUND, _FOLLOW_UP],
        [],
        model="us.anthropic.claude-opus-4-8",
        response_format=response_format,
        counted_model="anthropic.claude-opus-4-8",
    )

    assert counted == converse_sent


_CITY_SCHEMA: Final = {
    "type": "object",
    "properties": {"city": {"type": "string"}, "summary": {"type": "string"}},
    "required": ["city", "summary"],
}
_LOOKAROUND_SCHEMA: Final = {
    "type": "object",
    "properties": {"city": {"type": "string", "pattern": "^(?=.*a).+$"}},
    "required": ["city"],
}
_DEFS_SCHEMA: Final = {
    "type": "object",
    "properties": {"home": {"$ref": "#/$defs/place"}, "work": {"$ref": "#/$defs/place"}},
    "required": ["home", "work"],
    "$defs": {"place": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
}
_OPUS_4_1: Final = "us.anthropic.claude-opus-4-1-20250805-v1:0"
_SONNET_5_5: Final = "us.anthropic.claude-sonnet-5-5"
_OPUS_5_5: Final = "us.anthropic.claude-opus-5-5"
_HAIKU_5_5: Final = "us.anthropic.claude-haiku-5-5"
_SONNET_4_5: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
_OPUS_4_5: Final = "us.anthropic.claude-opus-4-5-20251101-v1:0"
_SONNET_4_6: Final = "us.anthropic.claude-sonnet-4-6"


def _as_anthropic_tool(tool: JsonValue) -> JsonValue:
    match tool:
        case {"toolSpec": {"name": name, "description": description, "inputSchema": {"json": schema}}}:
            return {"name": name, "description": description, "input_schema": schema}
        case _:
            return tool


def _sent_tools(body: Mapping[str, JsonValue]) -> list[JsonValue]:
    match body:
        case {"toolConfig": {"tools": list(tools)}}:
            return [_as_anthropic_tool(tool) for tool in tools]
        case {"tools": list(tools)}:
            return tools
        case _:
            return []


def _forced_tool(body: Mapping[str, JsonValue]) -> str | None:
    match body:
        case {"toolConfig": {"toolChoice": {"tool": {"name": str(name)}}}} | {
            "tool_choice": {"type": "tool", "name": str(name)}
        }:
            return name
        case _:
            return None


def _output_schema(body: Mapping[str, JsonValue]) -> JsonValue:
    match body:
        case {"outputConfig": {"textFormat": {"structure": {"jsonSchema": {"schema": str(schema)}}}}}:
            return _JSON_BODY.validate_json(schema)
        case {"output_config": {"format": {"type": "json_schema", "schema": schema}}}:
            return schema
        case _:
            return None


def _structured_output_sent(body: Mapping[str, JsonValue]) -> tuple[list[JsonValue], str | None, JsonValue]:
    return _sent_tools(body), _forced_tool(body), _output_schema(body)


def _count_body(request: httpx.Request) -> Mapping[str, JsonValue]:
    if request.url.path.endswith("/messages/count_tokens"):
        return _JSON_BODY.validate_json(request.content)
    return _counted_body(request)


async def _messages_inference_and_count_bodies(
    deployment_model: str,
    model: str,
    runtime: tuple[int, Mapping[str, object]],
    output_format: dict[str, JsonValue] | None,
    count_options: dict[str, JsonValue],
    tools: tuple[dict[str, JsonValue], ...] = (),
    deployment_params: Mapping[str, JsonValue] = MappingProxyType({}),
    messages: tuple[dict[str, JsonValue], ...] = ({"role": "user", "content": "Weather in SF?"},),
) -> tuple[Mapping[str, JsonValue], Mapping[str, JsonValue]]:
    inference: Final = _Bedrock(runtime=(200, _CONVERSE_REPLY), mantle=(200, _CONVERSE_REPLY))
    await litellm.anthropic.messages.acreate(
        model=deployment_model,
        messages=copy.deepcopy(list(messages)),
        max_tokens=4096,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(inference)),
        **({} if "output_config" in count_options else {"output_format": output_format}),
        **({"tools": copy.deepcopy(list(tools))} if tools else {}),
        **copy.deepcopy(count_options),
        **DEPLOYMENT["litellm_params"],
        **deployment_params,
    )
    bedrock: Final = _Bedrock(runtime=runtime, mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model,
        messages=list(messages),
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], "model": deployment_model, **deployment_params}},
        request_model=model,
        tools=list(tools) or None,
        output_format=output_format,
        count_options=count_options,
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 27)
    return _JSON_BODY.validate_json(inference.requests[0].content), _count_body(bedrock.requests[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_model", "model", "runtime", "schema", "count_options"),
    (
        (f"bedrock/converse/{_OPUS_4_1}", _OPUS_4_1, (200, {"inputTokens": 27}), _CITY_SCHEMA, {}),
        (f"bedrock/converse/{_OPUS_4_1}", _OPUS_4_1, (200, {"inputTokens": 27}), _DEFS_SCHEMA, {}),
        (
            f"bedrock/converse/{_OPUS_4_1}",
            _OPUS_4_1,
            (200, {"inputTokens": 27}),
            _CITY_SCHEMA,
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        ),
        (
            f"bedrock/converse/{_SONNET_5_5}",
            _SONNET_5_5,
            (400, UNSUPPORTED),
            _CITY_SCHEMA,
            {"output_config": {"format": {"type": "json_schema", "schema": _CITY_SCHEMA}, "effort": "low"}},
        ),
        (f"bedrock/converse/{_SONNET_5_5}", _SONNET_5_5, (400, UNSUPPORTED), _CITY_SCHEMA, {}),
        (f"bedrock/converse/{_SONNET_4_5}", _SONNET_4_5, (200, {"inputTokens": 27}), _CITY_SCHEMA, {}),
        (f"bedrock/converse/{_SONNET_5_5}", _SONNET_5_5, (400, UNSUPPORTED), _LOOKAROUND_SCHEMA, {}),
        (
            f"bedrock/converse/{_SONNET_5_5}",
            _SONNET_5_5,
            (400, UNSUPPORTED),
            _LOOKAROUND_SCHEMA,
            {"output_config": {"format": {"type": "json_schema", "schema": _LOOKAROUND_SCHEMA}}},
        ),
    ),
    ids=(
        "converse_forced_json_tool",
        "converse_json_tool_with_defs",
        "converse_unforced_json_tool_while_thinking",
        "converse_native_output_from_output_config",
        "converse_native_output_from_output_format",
        "converse_native_output_counted_on_runtime",
        "converse_unforced_json_tool_for_a_schema_native_output_rejects",
        "converse_json_tool_from_output_config",
    ),
)
async def test_claude_messages_count_sends_the_structured_output_inference_sends(
    deployment_model: str,
    model: str,
    runtime: tuple[int, Mapping[str, object]],
    schema: dict[str, JsonValue],
    count_options: dict[str, JsonValue],
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        deployment_model, model, runtime, {"type": "json_schema", "schema": schema}, count_options
    )

    sent: Final = _structured_output_sent(inference_body)
    assert sent != ([], None, None)
    assert _structured_output_sent(counted_body) == sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_model", "model", "runtime"),
    (
        (f"bedrock/converse/{_OPUS_4_1}", _OPUS_4_1, (200, {"inputTokens": 27})),
        (f"bedrock/converse/{_SONNET_5_5}", _SONNET_5_5, (400, UNSUPPORTED)),
    ),
    ids=("converse_forced_json_tool", "converse_native_output_counted_on_mantle"),
)
async def test_claude_converse_messages_count_sends_the_structured_output_the_deployment_configures(
    deployment_model: str,
    model: str,
    runtime: tuple[int, Mapping[str, object]],
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        deployment_model,
        model,
        runtime,
        None,
        {"output_config": {"format": {"type": "json_schema", "schema": _CITY_SCHEMA}}},
    )

    sent: Final = _structured_output_sent(inference_body)
    assert sent != ([], None, None)
    assert _structured_output_sent(counted_body) == sent


def _tool_name(tool: JsonValue) -> JsonValue:
    return tool.get("name") if isinstance(tool, dict) else None


_MESSAGES_WEATHER_TOOL: Final[dict[str, JsonValue]] = {
    "name": "get_weather",
    "description": "Get the weather for a city",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_choice",
    ({"type": "auto"}, {"type": "any"}, {"type": "tool", "name": "get_weather"}),
    ids=("auto", "any", "named_tool"),
)
async def test_claude_converse_messages_count_keeps_the_caller_tool_choice_beside_the_json_tool(
    tool_choice: dict[str, JsonValue],
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_OPUS_4_1}",
        _OPUS_4_1,
        (400, UNSUPPORTED),
        {"type": "json_schema", "schema": _CITY_SCHEMA},
        {"tool_choice": tool_choice},
        tools=(_MESSAGES_WEATHER_TOOL,),
    )

    inference_tools, inference_choice, _ = _structured_output_sent(inference_body)
    counted_tools, counted_choice, _ = _structured_output_sent(counted_body)
    assert [_tool_name(tool) for tool in counted_tools] == [_tool_name(tool) for tool in inference_tools]
    assert [_tool_name(tool) for tool in inference_tools] == ["json_tool_call", "get_weather"]
    assert counted_tools[0] == inference_tools[0]
    assert counted_choice == inference_choice


@pytest.mark.asyncio
async def test_claude_converse_messages_count_leaves_the_json_tool_unforced_for_the_deployment_reasoning_effort() -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_OPUS_4_1}",
        _OPUS_4_1,
        (200, {"inputTokens": 27}),
        {"type": "json_schema", "schema": _CITY_SCHEMA},
        {},
        deployment_params={"reasoning_effort": "low"},
    )

    sent: Final = _structured_output_sent(inference_body)
    assert sent[0] != []
    assert _structured_output_sent(counted_body) == sent


@pytest.mark.asyncio
async def test_claude_converse_messages_count_drops_only_a_malformed_output_schema_under_drop_params() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=_OPUS_4_1,
        messages=MESSAGES,
        contents=None,
        deployment={
            "litellm_params": {**DEPLOYMENT["litellm_params"], "model": f"bedrock/converse/{_OPUS_4_1}", "drop_params": True}
        },
        request_model=_OPUS_4_1,
        output_format={"type": "json_schema", "schema": "nope"},
        count_options={"thinking": {"type": "enabled", "budget_tokens": 1024}},
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 27)
    sent: Final = _count_body(bedrock.requests[-1])
    assert _structured_output_sent(sent) == ([], None, None)
    assert _thinking_and_effort_sent(sent)[0] == {"type": "enabled", "budget_tokens": 1024}


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", (False, True), ids=("default", "drop_params"))
async def test_claude_converse_messages_count_without_a_schema_still_counts_a_tool_choice_inference_rejects(
    drop_params: bool,
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=_OPUS_4_1,
        messages=MESSAGES,
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": f"bedrock/converse/{_OPUS_4_1}",
                "drop_params": drop_params,
            }
        },
        request_model=_OPUS_4_1,
        tools=[_MESSAGES_WEATHER_TOOL],
        count_options={"tool_choice": {"type": "nope"}},
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 27)


@pytest.mark.asyncio
async def test_claude_converse_messages_count_rejects_a_schema_request_whose_tool_choice_inference_rejects() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=_OPUS_4_1,
        messages=MESSAGES,
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], "model": f"bedrock/converse/{_OPUS_4_1}"}},
        request_model=_OPUS_4_1,
        tools=[_MESSAGES_WEATHER_TOOL],
        output_format={"type": "json_schema", "schema": _CITY_SCHEMA},
        count_options={"tool_choice": {"type": "nope"}},
    )

    assert result is not None
    assert (result.error, result.status_code) == (True, 400)
    assert bedrock.requests == ()


def _thinking_and_effort_sent(body: Mapping[str, JsonValue]) -> tuple[JsonValue, JsonValue, JsonValue]:
    converse_fields: Final = body.get("additionalModelRequestFields")
    fields: Final = converse_fields if isinstance(converse_fields, dict) else body
    output_config: Final = fields.get("output_config")
    return (
        fields.get("thinking"),
        output_config.get("effort") if isinstance(output_config, dict) else None,
        fields.get("anthropic_beta"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "output_format", "count_options", "deployment_params"),
    (
        (_OPUS_4_5, None, {"output_config": {"effort": "low"}}, {}),
        (_OPUS_4_1, None, {}, {"reasoning_effort": "low"}),
        (
            _OPUS_4_1,
            {"type": "json_schema", "schema": _CITY_SCHEMA},
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            {},
        ),
    ),
    ids=("effort_behind_its_beta", "deployment_reasoning_effort", "thinking_beside_the_json_tool"),
)
async def test_claude_converse_messages_count_sends_the_thinking_and_effort_inference_sends(
    model: str,
    output_format: dict[str, JsonValue] | None,
    count_options: dict[str, JsonValue],
    deployment_params: Mapping[str, JsonValue],
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{model}",
        model,
        (200, {"inputTokens": 27}),
        output_format,
        count_options,
        deployment_params=deployment_params,
    )

    sent: Final = _thinking_and_effort_sent(inference_body)
    assert sent[:2] != (None, None)
    assert _thinking_and_effort_sent(counted_body) == sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output_format", "count_options", "deployment_params"),
    (
        (None, {"output_config": {"effort": "low"}}, {}),
        (None, {}, {"reasoning_effort": "low"}),
        (None, {"thinking": {"type": "adaptive"}}, {}),
        (None, {"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}}, {}),
        (
            {"type": "json_schema", "schema": _CITY_SCHEMA},
            {"output_config": {"format": {"type": "json_schema", "schema": _CITY_SCHEMA}, "effort": "high"}},
            {},
        ),
    ),
    ids=(
        "effort",
        "deployment_reasoning_effort",
        "adaptive_thinking",
        "adaptive_thinking_and_effort",
        "effort_beside_schema",
    ),
)
async def test_claude_converse_messages_count_leaves_out_the_adaptive_thinking_and_effort_bedrock_does_not_count(
    output_format: dict[str, JsonValue] | None,
    count_options: dict[str, JsonValue],
    deployment_params: Mapping[str, JsonValue],
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_SONNET_4_6}",
        _SONNET_4_6,
        (200, {"inputTokens": 27}),
        output_format,
        count_options,
        deployment_params=deployment_params,
    )

    assert _thinking_and_effort_sent(inference_body)[:2] != (None, None)
    assert _thinking_and_effort_sent(counted_body)[:2] == (None, None)
    assert _output_schema(counted_body) == _output_schema(inference_body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output_format", "count_options", "deployment_params"),
    (
        (None, {}, {"reasoning_effort": "low", "additional_drop_params": ["reasoning_effort"]}),
        (
            None,
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            {"additional_drop_params": ["thinking"]},
        ),
        (
            {"type": "json_schema", "schema": _CITY_SCHEMA},
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
            {"additional_drop_params": ["thinking"]},
        ),
    ),
    ids=("deployment_reasoning_effort", "client_thinking", "client_thinking_beside_the_json_tool"),
)
async def test_claude_converse_messages_count_leaves_out_the_params_the_deployment_drops(
    output_format: dict[str, JsonValue] | None,
    count_options: dict[str, JsonValue],
    deployment_params: Mapping[str, JsonValue],
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_OPUS_4_1}",
        _OPUS_4_1,
        (200, {"inputTokens": 27}),
        output_format,
        count_options,
        deployment_params=deployment_params,
    )

    assert _thinking_and_effort_sent(inference_body)[:2] == (None, None)
    assert _thinking_and_effort_sent(counted_body)[:2] == (None, None)
    assert _output_schema(counted_body) == _output_schema(inference_body)


@pytest.mark.asyncio
async def test_claude_converse_messages_count_sends_the_effort_and_context_management_betas_together() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 1}))
    spec: Final[dict[str, JsonValue]] = {"edits": [{"type": "clear_tool_uses_20250919"}]}

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=_OPUS_4_5,
        messages=MESSAGES,
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], "model": f"bedrock/converse/{_OPUS_4_5}"}},
        request_model=_OPUS_4_5,
        context_management=CountContextManagement(spec=spec, drop_invalid_edits=False),
        count_options={"output_config": {"effort": "low"}},
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 27)
    counted_body: Final = _invoke_body(bedrock.requests[0])
    betas: Final = counted_body["anthropic_beta"]
    assert isinstance(betas, list)
    assert {"context-management-2025-06-27", "effort-2025-11-24"} <= set(betas)
    assert counted_body["context_management"] == spec
    assert _thinking_and_effort_sent(counted_body)[1] == "low"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "budget"),
    ((_OPUS_4_1, 4096), (_SONNET_4_6, max_output_tokens(_SONNET_4_6, "bedrock"))),
    ids=("below_the_listed_output_cap", "at_the_listed_output_cap"),
)
async def test_claude_converse_messages_count_leaves_room_above_the_thinking_budget(model: str, budget: int) -> None:
    _, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{model}",
        model,
        (200, {"inputTokens": 27}),
        None,
        {"thinking": {"type": "enabled", "budget_tokens": budget}},
    )

    max_tokens: Final = counted_body.get("max_tokens")
    assert isinstance(max_tokens, int)
    assert max_tokens > budget


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("thinking", "beta"),
    (
        ({"type": "enabled", "budget_tokens": 1024, "display": "updates"}, ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER),
        ({"type": "adaptive", "display": "updates"}, ANTHROPIC_THINKING_DISPLAY_UPDATES_BETA_HEADER),
        (
            {"type": "enabled", "budget_tokens": 1024, "block_binding": {"prefix_mismatch_behavior": "error"}},
            ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
        ),
        (
            {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            ANTHROPIC_THINKING_BINDING_CONTROLS_BETA_HEADER,
        ),
    ),
    ids=("enabled_display", "adaptive_display", "enabled_block_binding", "adaptive_block_binding"),
)
async def test_claude_converse_messages_count_leaves_the_thinking_controls_off_the_runtime_count(
    thinking: dict[str, JsonValue], beta: str
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_SONNET_4_6}", _SONNET_4_6, (200, {"inputTokens": 27}), None, {"thinking": thinking}
    )

    inference_thinking, _, inference_betas = _thinking_and_effort_sent(inference_body)
    counted_thinking, _, counted_betas = _thinking_and_effort_sent(counted_body)
    assert isinstance(inference_thinking, dict) and isinstance(inference_betas, list)
    assert beta in inference_betas
    assert beta not in (counted_betas if isinstance(counted_betas, list) else [])
    assert counted_thinking == (
        None if inference_thinking.get("type") == "adaptive" else {"type": "enabled", "budget_tokens": 1024}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count_model", "counted_thinking"),
    ((_OPUS_5_5, {"type": "disabled"}), (_SONNET_5_5, {"type": "between_tools"})),
    ids=("count_model_without_between_tools", "count_model_with_between_tools"),
)
async def test_claude_converse_messages_count_sends_disabled_thinking_in_a_form_the_count_model_takes(
    count_model: str, counted_thinking: dict[str, JsonValue]
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_SONNET_5_5}",
        f"bedrock_mantle/{count_model}",
        (200, {"inputTokens": 27}),
        None,
        {"thinking": {"type": "disabled"}},
    )

    assert _thinking_and_effort_sent(inference_body)[0] == {"type": "between_tools"}
    assert _thinking_and_effort_sent(counted_body)[0] == counted_thinking


@pytest.mark.asyncio
async def test_claude_converse_messages_count_keeps_between_tools_for_a_deployment_model_without_it() -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_HAIKU_5_5}",
        f"bedrock_mantle/{_OPUS_5_5}",
        (200, {"inputTokens": 27}),
        None,
        {"thinking": {"type": "between_tools"}},
    )

    assert _thinking_and_effort_sent(counted_body)[0] == _thinking_and_effort_sent(inference_body)[0]


def _as_counted_tool(tool: JsonValue) -> JsonValue:
    match tool:
        case {"toolSpec": {"name": name, "inputSchema": {"json": schema}, **spec}}:
            return {"name": name, **spec, "input_schema": schema}
        case _:
            return tool


def _tool_specs(body: Mapping[str, JsonValue]) -> list[JsonValue]:
    match body:
        case {"toolConfig": {"tools": list(tools)}}:
            return [tool for tool in tools if isinstance(tool, dict) and "toolSpec" in tool]
        case _:
            return []


def _computer_use_tools(body: Mapping[str, JsonValue]) -> list[JsonValue]:
    match body:
        case {"additionalModelRequestFields": {"tools": list(tools)}}:
            return tools
        case _:
            return []


def _tools_converse_sends(body: Mapping[str, JsonValue]) -> list[JsonValue]:
    return [*map(_as_counted_tool, _tool_specs(body)), *_computer_use_tools(body)]


_CLAUDE_CODE_STYLE_TOOLS: Final[tuple[dict[str, JsonValue], ...]] = (
    {**_MESSAGES_WEATHER_TOOL, "eager_input_streaming": True, "cache_control": {"type": "ephemeral"}},
    {"type": "computer_20251124", "name": "computer", "display_width_px": 1024, "display_height_px": 768},
    {"type": "bash_20250124", "name": "bash"},
    {
        "name": "lookup",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "count_options",
    ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, {}),
    ids=("thinking", "no-thinking"),
)
async def test_claude_converse_messages_count_sends_the_tools_converse_inference_sends(
    count_options: dict[str, JsonValue],
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_SONNET_4_6}",
        _SONNET_4_6,
        (200, {"inputTokens": 27}),
        None,
        count_options,
        _CLAUDE_CODE_STYLE_TOOLS,
    )

    assert _sent_tools(counted_body) == _tools_converse_sends(inference_body)


@pytest.mark.asyncio
async def test_claude_converse_messages_count_sends_a_tool_converse_cannot_translate_as_the_client_sent_it() -> None:
    tool: Final[dict[str, JsonValue]] = {"name": "lookup", "input_schema": None}
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=_SONNET_4_6,
        messages=[{"role": "user", "content": "Weather in SF?"}],
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], "model": f"bedrock/converse/{_SONNET_4_6}"}},
        request_model=_SONNET_4_6,
        tools=[tool],
        count_options={"thinking": {"type": "enabled", "budget_tokens": 1024}},
    )

    assert result is not None and result.total_tokens == 27
    assert _sent_tools(_count_body(bedrock.requests[-1])) == [tool]


def _tool_choice_sent(body: Mapping[str, JsonValue]) -> JsonValue:
    match body:
        case {"toolConfig": {"toolChoice": {"tool": {"name": str(name)}}}} | {
            "tool_choice": {"type": "tool", "name": str(name)}
        }:
            return name
        case {"toolConfig": {"toolChoice": {"any": dict()}}} | {"tool_choice": {"type": "any"}}:
            return "any"
        case {"toolConfig": {"toolChoice": {"auto": dict()}}} | {"tool_choice": {"type": "auto"}}:
            return "auto"
        case _:
            return None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools", "tool_choice"),
    (
        ((_MESSAGES_WEATHER_TOOL,), {"type": "auto"}),
        ((_MESSAGES_WEATHER_TOOL,), {"type": "any"}),
        (({**_MESSAGES_WEATHER_TOOL, "name": "1st_weather"},), {"type": "tool", "name": "1st_weather"}),
        (({"type": "memory_20250818", "name": "memory"},), {"type": "any"}),
        (({"type": "bash_20250124", "name": "bash"},), {"type": "any"}),
        ((), {"type": "auto"}),
    ),
    ids=(
        "auto",
        "any",
        "tool_name_converse_renames",
        "only_a_tool_converse_drops",
        "only_an_anthropic_typed_tool",
        "no_tools",
    ),
)
async def test_claude_converse_messages_count_on_mantle_sends_the_tool_choice_converse_inference_sends(
    tools: tuple[dict[str, JsonValue], ...], tool_choice: dict[str, JsonValue]
) -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_OPUS_4_1}", _OPUS_4_1, (400, UNSUPPORTED), None, {"tool_choice": tool_choice}, tools
    )

    assert [_tool_name(tool) for tool in _sent_tools(counted_body)] == [
        _tool_name(tool) for tool in _tools_converse_sends(inference_body)
    ]
    assert _tool_choice_sent(counted_body) == _tool_choice_sent(inference_body)


class _RuntimeFailsToCountStructuredOutput:
    def __init__(self) -> None:
        self.requests: tuple[httpx.Request, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        if request.url.path.endswith("/messages/count_tokens"):
            return httpx.Response(200, json={"input_tokens": 27}, request=request)
        if _structured_output_sent(_count_body(request))[1] is not None:
            return _unexpected_error(request)
        return httpx.Response(400, json=UNSUPPORTED, request=request)


@pytest.mark.asyncio
async def test_claude_converse_messages_count_on_mantle_without_the_json_tool_drops_its_forced_tool_choice() -> None:
    bedrock: Final = _RuntimeFailsToCountStructuredOutput()

    result: Final = await BedrockTokenCounter(
        client=AsyncHTTPHandler(transport=httpx.MockTransport(bedrock))
    ).count_tokens(
        model_to_use=_OPUS_4_1,
        messages=[{"role": "user", "content": "Weather in SF?"}],
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], "model": f"bedrock/converse/{_OPUS_4_1}"}},
        request_model=_OPUS_4_1,
        tools=[_MESSAGES_WEATHER_TOOL],
        output_format={"type": "json_schema", "schema": _CITY_SCHEMA},
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 27)
    mantle_body: Final = _count_body(bedrock.requests[-1])
    assert [_tool_name(tool) for tool in _sent_tools(mantle_body)] == ["get_weather"]
    assert _forced_tool(mantle_body) is None


_STRICT_TOOL_REJECTION: Final = "tools.0.custom: For 'object' type, 'additionalProperties' must be explicitly set to false"


class _RejectsStrictTools:
    def __init__(self, mantle: tuple[int, str] = (404, "The model does not exist.")) -> None:
        self.mantle: Final = mantle
        self.requests: tuple[httpx.Request, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        if request.url.path.endswith("/messages/count_tokens"):
            return httpx.Response(self.mantle[0], json={"message": self.mantle[1]}, request=request)
        if any(isinstance(tool, dict) and "strict" in tool for tool in _sent_tools(_count_body(request))):
            return httpx.Response(400, json={"message": _STRICT_TOOL_REJECTION}, request=request)
        return httpx.Response(200, json={"inputTokens": 27}, request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drop_params", "mantle", "expected"),
    (
        (True, (404, "The model does not exist."), (False, None, 27)),
        (True, (403, "User is not authorized to perform: bedrock-mantle:CountTokens"), (False, None, 27)),
        (False, (404, "The model does not exist."), (True, 400, 0)),
    ),
    ids=(
        "drop_params_recounts_without_strict",
        "drop_params_recounts_without_strict_when_mantle_refuses_access",
        "default_answers_the_runtime_400",
    ),
)
async def test_claude_converse_messages_count_follows_inference_when_bedrock_rejects_a_strict_tool(
    drop_params: bool, mantle: tuple[int, str], expected: tuple[bool, int | None, int]
) -> None:
    bedrock: Final = _RejectsStrictTools(mantle)

    result: Final = await BedrockTokenCounter(
        client=AsyncHTTPHandler(transport=httpx.MockTransport(bedrock))
    ).count_tokens(
        model_to_use=_SONNET_4_6,
        messages=[{"role": "user", "content": "Weather in SF?"}],
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": f"bedrock/converse/{_SONNET_4_6}",
                "drop_params": drop_params,
            }
        },
        request_model=_SONNET_4_6,
        tools=[
            {"name": "lookup", "input_schema": {"type": "object", "properties": {}}, "strict": True},
            {"type": "bash_20250124", "name": "bash"},
        ],
    )

    assert result is not None
    assert (result.error, result.status_code, result.total_tokens) == expected
    assert (_STRICT_TOOL_REJECTION in (result.error_message or "")) == result.error
    assert [_tool_name(tool) for tool in _sent_tools(_count_body(bedrock.requests[-1]))] == ["lookup", "bash"]


class _MantleRejectsStrictTools:
    def __init__(self) -> None:
        self.requests: tuple[httpx.Request, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        if not request.url.path.endswith("/messages/count_tokens"):
            return httpx.Response(400, json=UNSUPPORTED, request=request)
        if any(isinstance(tool, dict) and "strict" in tool for tool in _sent_tools(_count_body(request))):
            return httpx.Response(400, json={"message": _STRICT_TOOL_REJECTION}, request=request)
        return httpx.Response(200, json={"input_tokens": 27}, request=request)


@pytest.mark.asyncio
async def test_claude_converse_messages_count_recounts_without_strict_when_mantle_rejects_it_after_runtime_cannot_count() -> (
    None
):
    bedrock: Final = _MantleRejectsStrictTools()

    result: Final = await BedrockTokenCounter(
        client=AsyncHTTPHandler(transport=httpx.MockTransport(bedrock))
    ).count_tokens(
        model_to_use=_OPUS_4_1,
        messages=[{"role": "user", "content": "Weather in SF?"}],
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": f"bedrock/converse/{_OPUS_4_1}",
                "drop_params": True,
            }
        },
        request_model=_OPUS_4_1,
        tools=[
            {"name": "lookup", "input_schema": {"type": "object", "properties": {}}, "strict": True},
            {"type": "bash_20250124", "name": "bash"},
        ],
    )

    assert result is not None
    assert (result.error, result.status_code, result.total_tokens) == (False, None, 27)
    assert not any("strict" in tool for tool in _sent_tools(_count_body(bedrock.requests[-1])) if isinstance(tool, dict))


@pytest.mark.asyncio
async def test_claude_converse_messages_count_sends_the_client_tools_when_the_adapter_cannot_translate_them() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=_SONNET_4_6,
        messages=[{"role": "user", "content": "Weather in SF?"}],
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": f"bedrock/converse/{_SONNET_4_6}",
                "mcp_servers": [{"type": "url", "url": "https://mcp.example.com", "name": "docs"}],
            }
        },
        request_model=_SONNET_4_6,
        tools=[_MESSAGES_WEATHER_TOOL],
    )

    assert result is not None and result.total_tokens == 27
    assert _sent_tools(_count_body(bedrock.requests[-1])) == [_MESSAGES_WEATHER_TOOL]


@pytest.mark.asyncio
async def test_claude_converse_messages_count_on_mantle_sends_the_client_tools_when_options_cannot_translate() -> None:
    tool: Final = {**_MESSAGES_WEATHER_TOOL, "name": "1st_weather"}
    bedrock: Final = _Bedrock(runtime=(400, UNSUPPORTED), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=_OPUS_4_1,
        messages=[{"role": "user", "content": "Weather in SF?"}],
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], "model": f"bedrock/converse/{_OPUS_4_1}"}},
        request_model=_OPUS_4_1,
        tools=[tool],
        count_options={"tool_choice": {"type": "nope"}},
    )

    assert result is not None and result.total_tokens == 27
    assert _sent_tools(_count_body(bedrock.requests[-1])) == [tool]


@pytest.mark.asyncio
@pytest.mark.parametrize("modify_params", (False, True), ids=("modify_params_off", "modify_params"))
@pytest.mark.parametrize(
    ("model", "runtime"),
    ((_SONNET_4_6, (200, {"inputTokens": 27})), (_OPUS_4_1, (400, UNSUPPORTED))),
    ids=("runtime", "mantle"),
)
async def test_claude_converse_messages_count_drops_the_thinking_inference_drops_for_tool_history_without_it(
    model: str, runtime: tuple[int, Mapping[str, object]], modify_params: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{model}",
        model,
        runtime,
        None,
        {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        (_MESSAGES_WEATHER_TOOL,),
        messages=(
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "SF"}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny"}]},
        ),
    )

    assert (_thinking_and_effort_sent(inference_body)[0] is None) == modify_params
    assert _thinking_and_effort_sent(counted_body)[0] == _thinking_and_effort_sent(inference_body)[0]


def _unexpected_error(request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"message": "The system encountered an unexpected error."}, request=request)


def _unavailable(request: httpx.Request) -> httpx.Response:
    return httpx.Response(503, json={"message": "Service unavailable"}, request=request)


def _timed_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("timed out", request=request)


class _FailsToCountStructuredOutput:
    def __init__(self, failure: Callable[[httpx.Request], httpx.Response] = _unexpected_error) -> None:
        self.failure: Final = failure
        self.requests: tuple[httpx.Request, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        if _structured_output_sent(_count_body(request)) != ([], None, None):
            return self.failure(request)
        return httpx.Response(200, json={"inputTokens": 27}, request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", (_SONNET_4_6, _OPUS_4_1), ids=("native_output_format", "json_tool"))
async def test_claude_converse_messages_count_answers_without_a_structured_output_bedrock_fails_to_count(
    model: str,
) -> None:
    bedrock: Final = _FailsToCountStructuredOutput()

    result: Final = await BedrockTokenCounter(
        client=AsyncHTTPHandler(transport=httpx.MockTransport(bedrock))
    ).count_tokens(
        model_to_use=model,
        messages=[{"role": "user", "content": "Weather in SF?"}],
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], "model": f"bedrock/converse/{model}"}},
        request_model=model,
        output_format={"type": "json_schema", "schema": _CITY_SCHEMA},
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 27)
    assert [_structured_output_sent(_count_body(request)) == ([], None, None) for request in bedrock.requests] == [
        False,
        True,
    ]


def _dropped(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection reset by peer", request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_to_use", "deployment_model", "failure"),
    (
        (_SONNET_4_6, _SONNET_4_6, _unavailable),
        (_SONNET_4_6, _SONNET_4_6, _timed_out),
        (_SONNET_4_6, _SONNET_4_6, _dropped),
        ("bedrock_mantle/anthropic.claude-opus-5-5", "us.anthropic.claude-opus-5-5", _dropped),
    ),
    ids=("unavailable", "timed_out", "dropped", "dropped_on_mantle"),
)
async def test_claude_converse_messages_count_reports_a_failure_that_is_not_bedrock_failing_to_count_the_format(
    model_to_use: str, deployment_model: str, failure: Callable[[httpx.Request], httpx.Response]
) -> None:
    bedrock: Final = _FailsToCountStructuredOutput(failure)

    result: Final = await BedrockTokenCounter(
        client=AsyncHTTPHandler(transport=httpx.MockTransport(bedrock))
    ).count_tokens(
        model_to_use=model_to_use,
        messages=[{"role": "user", "content": "Weather in SF?"}],
        contents=None,
        deployment={
            "litellm_params": {**DEPLOYMENT["litellm_params"], "model": f"bedrock/converse/{deployment_model}"}
        },
        request_model=model_to_use,
        output_format={"type": "json_schema", "schema": _CITY_SCHEMA},
    )

    assert result is not None
    assert result.error
    assert [_structured_output_sent(_count_body(request)) for request in bedrock.requests].count(([], None, None)) == 0


@pytest.mark.asyncio
async def test_claude_invoke_messages_count_adds_no_json_tool_when_invoke_inference_sends_none() -> None:
    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/{_OPUS_4_1}", _OPUS_4_1, (200, {"inputTokens": 27}), {"type": "json_schema", "schema": _CITY_SCHEMA}, {}
    )

    assert _structured_output_sent(counted_body) == _structured_output_sent(inference_body)


@pytest.mark.asyncio
async def test_claude_converse_messages_count_keeps_the_effort_beside_the_native_output_format() -> None:
    output_format: Final = {"type": "json_schema", "schema": _CITY_SCHEMA}

    _, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_SONNET_5_5}",
        _SONNET_5_5,
        (400, UNSUPPORTED),
        output_format,
        {"output_config": {"format": output_format, "effort": "low"}},
    )

    output_config: Final = counted_body["output_config"]
    assert isinstance(output_config, dict)
    assert output_config["effort"] == "low"


@pytest.mark.asyncio
async def test_claude_converse_messages_count_leaves_out_an_output_format_converse_inference_ignores() -> None:
    output_format: Final = {"type": "text"}

    inference_body, counted_body = await _messages_inference_and_count_bodies(
        f"bedrock/converse/{_SONNET_5_5}",
        _SONNET_5_5,
        (400, UNSUPPORTED),
        output_format,
        {"output_config": {"format": output_format}},
    )

    assert "outputConfig" not in inference_body
    assert "output_config" not in counted_body


@pytest.mark.asyncio
@pytest.mark.parametrize("schema", ("nope", [1]))
async def test_claude_converse_messages_count_answers_400_for_a_malformed_output_schema_without_calling_bedrock(
    schema: JsonValue,
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=_OPUS_4_1,
        messages=MESSAGES,
        contents=None,
        deployment=_deployment(f"bedrock/converse/{_OPUS_4_1}"),
        request_model=_OPUS_4_1,
        output_format={"type": "json_schema", "schema": schema},
    )

    assert result is not None
    assert (result.error, result.status_code, result.rejected_before_provider_call) == (True, 400, True)
    assert bedrock.posted_hosts() == ()


@pytest.mark.asyncio
async def test_claude_converse_count_preserves_search_results_without_tools() -> None:
    messages: Final[list[dict[str, JsonValue]]] = [
        {"role": "user", "content": "What is XX?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tooluse_1",
                    "type": "function",
                    "function": {"name": "RAGRequest", "arguments": '{"query": "What is XX?"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tooluse_1",
            "content": "XX makes calls to Bedrock via LiteLLM.",
            "search_results": [
                {
                    "source": "https://www.xx.com/about",
                    "title": "About XX",
                    "content": [{"text": "XX makes calls to Bedrock via LiteLLM."}],
                    "citations": {"enabled": True},
                }
            ],
        },
    ]

    inference_body, counted_body = await _converse_inference_and_count_bodies(
        messages,
        [],
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        counted_model="anthropic.claude-sonnet-4-5-20250929-v1:0",
    )

    assert "toolConfig" not in inference_body
    assert inference_body["messages"][2] == {
        "role": "user",
        "content": [
            {
                "searchResult": {
                    "source": "https://www.xx.com/about",
                    "title": "About XX",
                    "content": [{"text": "XX makes calls to Bedrock via LiteLLM."}],
                    "citations": {"enabled": True},
                }
            }
        ],
    }
    assert counted_body["messages"][2] == {
        "role": "user",
        "content": [
            {
                "type": "search_result",
                "source": "https://www.xx.com/about",
                "title": "About XX",
                "content": [{"type": "text", "text": "XX makes calls to Bedrock via LiteLLM."}],
                "citations": {"enabled": True},
            }
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("modify_params", (False, True), ids=("modify_params_off", "modify_params"))
@pytest.mark.parametrize(
    "continue_content", ("Go on.", [{"type": "text", "text": "Go on."}]), ids=("string_content", "list_content")
)
@pytest.mark.parametrize(
    "messages, expected_sent",
    (
        ([_QUESTION, _ANSWER], (("user", "What is 2+2?"), ("assistant", "Four."), ("user", "Go on."))),
        ([_ANSWER, _QUESTION], (("user", "Go on."), ("assistant", "Four."), ("user", "What is 2+2?"))),
        (
            [_QUESTION, _ANSWER, {"role": "user", "content": ""}],
            (("user", "What is 2+2?"), ("assistant", "Four."), ("user", "Go on.")),
        ),
    ),
    ids=("ends_on_an_assistant_turn", "starts_on_an_assistant_turn", "ends_on_a_blank_user_turn"),
)
async def test_claude_converse_count_adds_the_continue_message_the_deployment_sets(
    messages: list[dict[str, JsonValue]],
    expected_sent: tuple[tuple[str, str], ...],
    continue_content: JsonValue,
    modify_params: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    converse_sent, counted = await _converse_sent_and_counted(
        messages, [], continue_settings={"user_continue_message": {"role": "user", "content": continue_content}}
    )

    assert converse_sent == expected_sent
    assert counted == converse_sent


@pytest.mark.asyncio
async def test_claude_converse_count_follows_inference_for_an_empty_continue_message() -> None:
    converse_sent, counted = await _converse_sent_and_counted(
        [_QUESTION, _ANSWER, {"role": "user", "content": ""}], [], continue_settings={"user_continue_message": {}}
    )

    assert counted == converse_sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blank_content",
    ([], None, "", [{"type": "text", "text": ""}]),
    ids=("empty_list", "null", "empty_string", "empty_text_block"),
)
@pytest.mark.parametrize(
    "modify_params, sent_for_blank",
    ((False, ()), (True, (("user", "Please continue."),))),
    ids=("dropped", "continued"),
)
async def test_claude_converse_count_matches_inference_for_an_earlier_empty_user_turn(
    blank_content: JsonValue,
    modify_params: bool,
    sent_for_blank: tuple[tuple[str, str], ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    converse_sent, counted = await _converse_sent_and_counted(
        [_QUESTION, _ANSWER, {"role": "user", "content": blank_content}, {"role": "user", "content": "And 3+3?"}], []
    )

    assert converse_sent == (
        ("user", "What is 2+2?"),
        ("assistant", "Four."),
        *sent_for_blank,
        ("user", "And 3+3?"),
    )
    assert counted == converse_sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blank_content",
    ([], None, "", [{"type": "text", "text": ""}]),
    ids=("empty_list", "null", "empty_string", "empty_text_block"),
)
async def test_claude_converse_count_drops_an_earlier_empty_user_turn_before_a_blank_last_turn(
    blank_content: JsonValue, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", False)

    inference_body, counted_body = await _converse_inference_and_count_bodies(
        [
            _QUESTION,
            _ANSWER,
            {"role": "user", "content": blank_content},
            {"role": "assistant", "content": "Six."},
            {"role": "user", "content": ""},
        ],
        [],
    )

    assert _sent_texts(inference_body)[-1][0] == "user"
    assert counted_body["messages"] == inference_body["messages"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blank_turn",
    (
        {"role": "user", "content": "", "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": [{"type": "text", "text": "", "cache_control": {"type": "ephemeral"}}]},
    ),
    ids=("marked_turn", "marked_block"),
)
async def test_claude_converse_count_keeps_the_cache_point_of_a_blank_last_user_turn(
    blank_turn: dict[str, JsonValue], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", False)

    inference_body, counted_body = await _converse_inference_and_count_bodies([_QUESTION, _ANSWER, blank_turn], [])

    inference_messages: Final = inference_body["messages"]
    counted_messages: Final = counted_body["messages"]
    assert isinstance(inference_messages, list) and isinstance(inference_messages[-1], dict)
    assert isinstance(counted_messages, list) and isinstance(counted_messages[-1], dict)
    inference_blocks: Final = inference_messages[-1]["content"]
    counted_blocks: Final = counted_messages[-1]["content"]
    assert isinstance(inference_blocks, list) and isinstance(counted_blocks, list)
    assert any(isinstance(block, dict) and "cachePoint" in block for block in inference_blocks)
    assert [isinstance(block, dict) and block.get("cache_control") for block in counted_blocks] == [
        {"type": "ephemeral"}
    ]
    assert _sent_texts(counted_body) == _sent_texts(inference_body)


@pytest.mark.asyncio
async def test_claude_converse_count_keeps_the_spaces_only_user_turn_inference_sends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", False)

    converse_sent, counted = await _converse_sent_and_counted(
        [_QUESTION, _ANSWER, {"role": "user", "content": "   "}, {"role": "user", "content": "And 3+3?"}], []
    )

    assert ("user", "   ") in converse_sent
    assert counted == converse_sent


@pytest.mark.asyncio
@pytest.mark.parametrize("block", ({"type": "text"}, {"type": "text", "text": None}), ids=("no_text", "null_text"))
async def test_claude_converse_count_answers_400_for_a_malformed_user_text_block(
    block: dict[str, JsonValue], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-haiku-5-5",
        messages=[_QUESTION, _ANSWER, {"role": "user", "content": [block]}],
        contents=None,
        deployment={
            "litellm_params": {**DEPLOYMENT["litellm_params"], "model": "bedrock/us.anthropic.claude-haiku-5-5"}
        },
        request_model="us.anthropic.claude-haiku-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.status_code) == (True, 400)
    assert not bedrock.requests


@pytest.mark.asyncio
async def test_claude_converse_count_keeps_string_user_content_when_it_lifts_a_system_message() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="bedrock_mantle/us.anthropic.claude-haiku-5-5",
        messages=[{"role": "system", "content": "Be brief."}, _QUESTION],
        contents=None,
        deployment={
            "litellm_params": {**DEPLOYMENT["litellm_params"], "model": "bedrock/us.anthropic.claude-haiku-5-5"}
        },
        request_model="us.anthropic.claude-haiku-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert result.error is False
    counted: Final = _JSON_BODY.validate_json(bedrock.requests[0].content)
    assert counted["messages"] == [_QUESTION]
    assert _texts(counted["system"]) == ("Be brief.",)


_IMAGE_PART: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


def _system_blocks(body: Mapping[str, JsonValue]) -> tuple[JsonValue, ...]:
    system: Final = body.get("system")
    blocks: Final = system if isinstance(system, list) else []
    return tuple(block.get("text") if isinstance(block, dict) else block for block in blocks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "system_content",
    (
        [{"type": "text", "text": "Be brief."}, _IMAGE_PART],
        [_IMAGE_PART, {"type": "text", "text": "Be brief."}],
        [_IMAGE_PART],
    ),
    ids=("text_then_image", "image_then_text", "only_an_image"),
)
async def test_claude_converse_count_sends_only_the_system_text_converse_inference_sends(
    system_content: JsonValue,
) -> None:
    credentials: Final = DEPLOYMENT["litellm_params"]
    deployment_model: Final = "bedrock/us.anthropic.claude-haiku-5-5"
    messages: Final = [{"role": "system", "content": system_content}, _QUESTION]
    inference: Final = _Bedrock(runtime=(200, _CONVERSE_REPLY), mantle=(200, _CONVERSE_REPLY))
    await litellm.acompletion(
        model=deployment_model,
        messages=copy.deepcopy(messages),
        max_tokens=8,
        client=AsyncHTTPHandler(transport=httpx.MockTransport(inference)),
        **credentials,
    )
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-haiku-5-5",
        messages=copy.deepcopy(messages),
        contents=None,
        deployment={"litellm_params": {**credentials, "model": deployment_model}},
        request_model="claude-haiku-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert result.error is False
    converse_body: Final = _JSON_BODY.validate_json(inference.requests[0].content)
    assert _system_blocks(_counted_body(bedrock.requests[0])) == _system_blocks(converse_body)
    assert _sent_texts(_counted_body(bedrock.requests[0])) == _sent_texts(converse_body)


@pytest.mark.asyncio
async def test_claude_converse_count_of_a_message_without_a_role_answers_bedrocks_400() -> None:
    bedrock: Final = _Bedrock(
        runtime=(400, {"message": "messages.0.role: Field required"}),
        mantle=(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "role"}}),
    )

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="us.anthropic.claude-haiku-5-5",
        messages=[{"content": "What is 2+2?"}],
        contents=None,
        deployment={
            "litellm_params": {**DEPLOYMENT["litellm_params"], "model": "bedrock/us.anthropic.claude-haiku-5-5"}
        },
        request_model="claude-haiku-5-5",
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.status_code) == (True, 400)


@pytest.mark.asyncio
async def test_claude_converse_count_of_tool_history_without_tools_logs_no_neutralizing_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    credentials: Final = DEPLOYMENT["litellm_params"]
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 27}), mantle=(200, {"input_tokens": 27}))

    with caplog.at_level("WARNING"):
        result: Final = await _counter(bedrock).count_tokens(
            model_to_use="us.anthropic.claude-haiku-5-5",
            messages=[_QUESTION, *_TOOL_ROUND, _FOLLOW_UP],
            contents=None,
            deployment={"litellm_params": {**credentials, "model": "bedrock/us.anthropic.claude-haiku-5-5"}},
            request_model="claude-haiku-5-5",
            messages_format="openai",
        )

    assert result is not None
    assert result.error is False
    assert ("user", "[tool result for call_1: 4]") in _sent_texts(_counted_body(bedrock.requests[0]))
    assert not any("neutralizing orphaned tool blocks" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_claude_chat_tool_use_counted_on_mantle_metadata_route_is_translated_too() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 412}), mantle=(200, {"input_tokens": 2177}))
    schema: Final = {"type": "object", "properties": {"city": {"type": "string"}}}

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="bedrock_mantle/global.anthropic.claude-opus-4-8",
        messages=[
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ],
        contents=None,
        deployment=DEPLOYMENT,
        request_model="claude-opus-4-8",
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": schema}}],
        messages_format="openai",
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 2177)
    assert bedrock.posted_hosts() == (MANTLE_HOST,)
    body: Final = _JSON_BODY.validate_json(bedrock.requests[0].content)
    assert body["tools"] == [{"name": "get_weather", "input_schema": schema, "type": "custom"}]
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Weather in SF?"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "sunny"}]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "host", "tokenizer", "expected_tokens"),
    (
        ("bedrock_mantle/anthropic.claude-opus-5-5", MANTLE_HOST, "bedrock_mantle_api", 271),
        ("mantle/anthropic.claude-opus-5-5", MANTLE_HOST, "bedrock_mantle_api", 271),
        ("bedrock/mantle/anthropic.claude-opus-5-5", MANTLE_HOST, "bedrock_mantle_api", 271),
        ("bedrock/mantle/openai.gpt-oss-120b", RUNTIME_HOST, "bedrock_api", 193),
        ("bedrock/anthropic.claude-3-haiku-20240307-v1:0", RUNTIME_HOST, "bedrock_api", 193),
    ),
)
async def test_qualified_counting_model_uses_its_endpoint_without_a_failed_probe(
    model: str, host: str, tokenizer: str, expected_tokens: int
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 193}), mantle=(200, {"input_tokens": 271}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model,
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
        request_model="served-model",
    )

    assert result is not None
    assert result.total_tokens == expected_tokens
    assert result.tokenizer_type == tokenizer
    assert bedrock.posted_hosts() == (host,)
    if host == MANTLE_HOST:
        assert _JSON_BODY.validate_json(bedrock.requests[0].content)["model"] == "anthropic.claude-opus-5-5"


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_param", ("api_base", "aws_bedrock_runtime_endpoint"))
async def test_mantle_route_counts_once_on_the_mantle_count_path_when_its_deployment_sets_an_endpoint(
    endpoint_param: str,
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 193}), mantle=(200, {"input_tokens": 271}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="mantle/anthropic.claude-opus-5-5",
        messages=MESSAGES,
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": "bedrock/mantle/anthropic.claude-opus-5-5",
                endpoint_param: f"https://{PRIVATE_MANTLE_HOST}",
            }
        },
        request_model="served-model",
    )

    assert result is not None
    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 271, "bedrock_mantle_api")
    assert tuple(request.url.path for request in bedrock.requests) == ("/anthropic/v1/messages/count_tokens",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_to_use", "expected_hosts"),
    (
        ("us.anthropic.claude-opus-5-5", (PRIVATE_RUNTIME_HOST, MANTLE_HOST)),
        ("bedrock_mantle/anthropic.claude-opus-5-5", (MANTLE_HOST,)),
        ("bedrock/mantle/anthropic.claude-opus-5-5", (MANTLE_HOST,)),
    ),
    ids=("runtime-retry", "cost-map-mantle-count-model", "configured-mantle-count-model"),
)
async def test_runtime_deployments_endpoint_never_receives_a_mantle_count(
    model_to_use: str, expected_hosts: tuple[str, ...]
) -> None:
    bedrock: Final = _Bedrock(runtime=(400, UNSUPPORTED), mantle=(200, {"input_tokens": 271}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=MESSAGES,
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": "bedrock/us.anthropic.claude-opus-5-5",
                "api_base": f"https://{PRIVATE_RUNTIME_HOST}",
            }
        },
        request_model="served-model",
    )

    assert result is not None
    assert (result.error, result.total_tokens) == (False, 271)
    assert bedrock.posted_hosts() == expected_hosts


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint_param", ("api_base", "aws_bedrock_runtime_endpoint"))
async def test_mantle_deployments_runtime_count_model_counts_on_bedrock_runtime_not_its_mantle_endpoint(
    endpoint_param: str,
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 193}), mantle=(200, {"input_tokens": 271}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=MESSAGES,
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": "bedrock/mantle/anthropic.claude-haiku-4-5",
                endpoint_param: f"https://{PRIVATE_MANTLE_HOST}",
            }
        },
        request_model="served-model",
    )

    assert result is not None
    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 193, "bedrock_api")
    assert bedrock.posted_hosts() == (RUNTIME_HOST,)


@pytest.mark.asyncio
async def test_mantle_deployments_runtime_count_model_counts_on_the_runtime_endpoint_it_sets_beside_api_base() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 193}), mantle=(200, {"input_tokens": 271}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=MESSAGES,
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": "bedrock/mantle/anthropic.claude-haiku-4-5",
                "api_base": f"https://{PRIVATE_MANTLE_HOST}",
                "aws_bedrock_runtime_endpoint": f"https://{PRIVATE_RUNTIME_HOST}",
            }
        },
        request_model="served-model",
    )

    assert result is not None
    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 193, "bedrock_api")
    assert bedrock.posted_hosts() == (PRIVATE_RUNTIME_HOST,)


@pytest.mark.asyncio
async def test_non_claude_mantle_deployment_keeps_its_runtime_count_on_its_own_endpoint() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 193}), mantle=(200, {"input_tokens": 271}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="bedrock/mantle/openai.gpt-oss-120b",
        messages=MESSAGES,
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": "bedrock/mantle/openai.gpt-oss-120b",
                "api_base": f"https://{PRIVATE_MANTLE_HOST}",
            }
        },
        request_model="served-model",
    )

    assert result is not None
    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 193, "bedrock_api")
    assert bedrock.posted_hosts() == (PRIVATE_MANTLE_HOST,)


@pytest.mark.asyncio
async def test_explicit_mantle_failure_does_not_probe_runtime() -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 193}), mantle=(404, UNSUPPORTED))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="bedrock_mantle/anthropic.claude-opus-5-5",
        messages=MESSAGES,
        contents=None,
        deployment=DEPLOYMENT,
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 404
    assert result.tokenizer_type == "bedrock_mantle_api"
    assert bedrock.posted_hosts() == (MANTLE_HOST,)


@pytest.mark.asyncio
@pytest.mark.parametrize("model_to_use", ("anthropic.claude-opus-5-5", "us.anthropic.claude-opus-5-5"))
@pytest.mark.parametrize(
    ("deployment_params", "expected_host"),
    (
        ({"model": "bedrock_mantle/anthropic.claude-opus-5-5"}, MANTLE_HOST),
        (
            {"model": "bedrock_mantle/anthropic.claude-opus-5-5", "api_base": f"https://{PRIVATE_MANTLE_HOST}/v1"},
            PRIVATE_MANTLE_HOST,
        ),
        ({"model": "anthropic.claude-opus-5-5", "custom_llm_provider": "bedrock_mantle"}, MANTLE_HOST),
    ),
    ids=("bedrock-mantle-model", "private-api-base", "custom-llm-provider"),
)
async def test_bedrock_mantle_deployment_counts_claude_once_on_its_mantle_endpoint(
    model_to_use: str, deployment_params: Mapping[str, str], expected_host: str
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 193}), mantle=(200, {"input_tokens": 271}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use=model_to_use,
        messages=MESSAGES,
        contents=None,
        deployment={"litellm_params": {**DEPLOYMENT["litellm_params"], **deployment_params}},
        request_model="served-model",
    )

    assert result is not None
    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 271, "bedrock_mantle_api")
    assert tuple((request.url.host, request.url.path) for request in bedrock.requests) == (
        (expected_host, "/anthropic/v1/messages/count_tokens"),
    )
    assert _JSON_BODY.validate_json(bedrock.requests[0].content)["model"] == "anthropic.claude-opus-5-5"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("runtime_endpoint", "expected_host"),
    ((None, RUNTIME_HOST), (f"https://{PRIVATE_RUNTIME_HOST}", PRIVATE_RUNTIME_HOST)),
    ids=("default-runtime-host", "configured-runtime-endpoint"),
)
async def test_bedrock_mantle_deployments_runtime_count_model_never_counts_on_its_mantle_api_base(
    runtime_endpoint: str | None, expected_host: str
) -> None:
    bedrock: Final = _Bedrock(runtime=(200, {"inputTokens": 193}), mantle=(200, {"input_tokens": 271}))

    result: Final = await _counter(bedrock).count_tokens(
        model_to_use="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=MESSAGES,
        contents=None,
        deployment={
            "litellm_params": {
                **DEPLOYMENT["litellm_params"],
                "model": "bedrock_mantle/anthropic.claude-haiku-4-5",
                "api_base": f"https://{PRIVATE_MANTLE_HOST}/v1",
                **({} if runtime_endpoint is None else {"aws_bedrock_runtime_endpoint": runtime_endpoint}),
            }
        },
        request_model="served-model",
    )

    assert result is not None
    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 193, "bedrock_api")
    assert bedrock.posted_hosts() == (expected_host,)
