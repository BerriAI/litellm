import asyncio
from typing import Final
from unittest.mock import AsyncMock

import httpx
import pytest
from botocore.credentials import RefreshableCredentials
from botocore.exceptions import TokenRetrievalError, UnauthorizedSSOTokenError

from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.count_tokens.handler import BedrockCountTokensHandler
from litellm.llms.bedrock.count_tokens.transformation import BedrockCountTokensConfig
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from tests.unit.llms.bedrock.event_loop_probe import EventLoopProbe
from tests.unit.llms.bedrock.event_loop_probe import host_in_loop_probing_vault


class _ProbedCountTokensHandler(BedrockCountTokensHandler):
    def __init__(self, probe: EventLoopProbe) -> None:
        super().__init__()
        self._probe = probe

    def get_credentials(
        self,
        **kwargs: object,  # kwargs-ok: mirrors the base resolver's keyword contract, which the probe ignores
    ) -> RefreshableCredentials:
        return self._probe.credentials()


@pytest.mark.asyncio
async def test_handle_count_tokens_request_signs_off_the_event_loop(monkeypatch):
    """Regression for issue #40165: the count_tokens handler signed on the loop, so botocore's blocking
    credential refresh inside SigV4 stalled every other request on the worker."""
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    probe = EventLoopProbe()
    client = AsyncMock(spec=AsyncHTTPHandler)
    client.post = AsyncMock(
        return_value=httpx.Response(
            200,
            json={"inputTokens": 7},
            request=httpx.Request("POST", "https://bedrock-runtime.us-west-2.amazonaws.com/"),
        )
    )
    release = asyncio.create_task(probe.release_refresh_from_the_loop())

    result = await _ProbedCountTokensHandler(probe).handle_count_tokens_request(
        request_data={
            "model": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
            "messages": [{"role": "user", "content": "hi"}],
        },
        litellm_params={"aws_region_name": "us-west-2"},
        resolved_model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        client=client,
    )
    await release

    assert result == {"input_tokens": 7}
    assert client.post.call_args.kwargs["headers"]["Authorization"].startswith("AWS4-HMAC-SHA256")
    assert probe.served_during_refresh is True


def _count_tokens_in_us_west_2(request: httpx.Request) -> httpx.Response:
    if request.url.host != "bedrock-runtime.us-west-2.amazonaws.com":
        return httpx.Response(404, request=request)
    return httpx.Response(200, json={"inputTokens": 7}, request=request)


@pytest.mark.asyncio
async def test_handle_count_tokens_request_looks_up_its_region_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIATESTACCESSKEY")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
    vault: Final = host_in_loop_probing_vault(monkeypatch, "AWS_REGION_NAME", "AWS_BEDROCK_RUNTIME_ENDPOINT")

    result = await BedrockCountTokensHandler().handle_count_tokens_request(
        request_data={"model": "us.anthropic.claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}]},
        litellm_params={},
        resolved_model="us.anthropic.claude-sonnet-5-5",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(_count_tokens_in_us_west_2)),
    )

    assert vault.read.is_set()
    assert not vault.read_on_loop.is_set()
    assert result == {"input_tokens": 7}


_AWS_SESSION_TOKEN: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
_PAYLOAD_HASH: Final = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_CANONICAL_REQUEST: Final = (
    "POST\n/model/us.anthropic.claude-sonnet-5-5/count-tokens\n\nhost:bedrock-runtime.us-west-2.amazonaws.com\n"
    f"x-amz-security-token:{_AWS_SESSION_TOKEN}\n\nhost;x-amz-security-token\n{_PAYLOAD_HASH}"
)


def _rejecting_the_signature(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        403,
        json={
            "message": "The request signature we calculated does not match the signature you provided.\n\n"
            f"The Canonical String for this request should have been\n'{_CANONICAL_REQUEST}'\n"
        },
        request=request,
    )


@pytest.mark.asyncio
async def test_a_rejected_count_tokens_call_keeps_the_signing_credential_out_of_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "".join(("ASIA", "EXAMPLEKEYID1234")))
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", _AWS_SESSION_TOKEN)
    monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")

    with pytest.raises(BedrockError) as caught:
        await BedrockCountTokensHandler().handle_count_tokens_request(
            request_data={"model": "us.anthropic.claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}]},
            litellm_params={},
            resolved_model="us.anthropic.claude-sonnet-5-5",
            client=AsyncHTTPHandler(transport=httpx.MockTransport(_rejecting_the_signature)),
        )

    assert caught.value.status_code == 403
    for shown in (caught.value.message, caught.value.response.text):
        assert shown.startswith('{"message":"The request signature we calculated does not match')
        assert _AWS_SESSION_TOKEN not in shown
        assert "/count-tokens" not in shown


_COUNTED_MODEL: Final = "us.anthropic.claude-opus-4-8"


@pytest.mark.parametrize(
    ("request_data", "problem"),
    [
        ({"model": _COUNTED_MODEL}, "Request must contain content to count tokens"),
        ({"model": _COUNTED_MODEL, "messages": []}, "messages parameter is required for Converse input"),
        ({"model": _COUNTED_MODEL, "messages": [{"role": "user"}]}, "Message 0 must have a 'content' field"),
        ({"model": _COUNTED_MODEL, "messages": [{"content": "hi"}]}, "Message 0 must have a 'role' field"),
        ({"model": _COUNTED_MODEL, "messages": ["hi"]}, "Message 0 must be a dictionary"),
        (
            {"model": _COUNTED_MODEL, "messages": [{"role": "user", "content": "hi"}, {"role": "assistant"}]},
            "Message 1 must have a 'content' field",
        ),
        ({"messages": [{"role": "user", "content": "hi"}]}, "model parameter is required"),
    ],
)
@pytest.mark.asyncio
async def test_handle_count_tokens_request_answers_400_for_a_malformed_body_without_calling_bedrock(
    request_data: dict[str, object], problem: str
) -> None:
    client: Final = AsyncMock(spec=AsyncHTTPHandler)

    with pytest.raises(BedrockError) as exc_info:
        await BedrockCountTokensHandler().handle_count_tokens_request(
            request_data=request_data,
            litellm_params={"aws_region_name": "us-east-1"},
            resolved_model=_COUNTED_MODEL,
            client=client,
        )

    assert (exc_info.value.status_code, exc_info.value.message) == (400, problem)
    client.post.assert_not_awaited()


class _FailingCredentialsCountTokensHandler(BedrockCountTokensHandler):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    def get_credentials(
        self,
        **kwargs: object,  # kwargs-ok: mirrors the base resolver's keyword contract, which this stub ignores
    ) -> RefreshableCredentials:
        raise self._error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "retry_hint"),
    (
        (UnauthorizedSSOTokenError(), False),
        (TokenRetrievalError(provider="sso", error_msg="Token has expired and refresh failed"), True),
    ),
    ids=("legacy-sso-profile", "sso-session-refresh-failed"),
)
async def test_handle_count_tokens_request_answers_401_for_an_expired_sso_session_without_calling_bedrock(
    monkeypatch: pytest.MonkeyPatch, error: Exception, retry_hint: bool
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    client: Final = AsyncMock(spec=AsyncHTTPHandler)

    with pytest.raises(BedrockError) as exc_info:
        await _FailingCredentialsCountTokensHandler(error).handle_count_tokens_request(
            request_data={"model": _COUNTED_MODEL, "messages": [{"role": "user", "content": "hi"}]},
            litellm_params={"aws_region_name": "us-east-1"},
            resolved_model=_COUNTED_MODEL,
            client=client,
        )

    assert exc_info.value.status_code == 401
    assert exc_info.value.message.startswith("No usable AWS credentials are set, so Bedrock can't count tokens")
    assert "aws sso login" in exc_info.value.message
    assert ("If that login is still valid, retry" in exc_info.value.message) is retry_hint, exc_info.value.message
    client.post.assert_not_awaited()


class TestBedrockCountTokensEndpoint:
    def _make_handler(self) -> BedrockCountTokensConfig:
        return BedrockCountTokensConfig()

    def test_default_endpoint(self):
        handler = self._make_handler()
        url = handler.get_bedrock_count_tokens_endpoint(
            model="amazon.nova-lite-v1:0",
            aws_region_name="us-east-1",
        )
        assert url == "https://bedrock-runtime.us-east-1.amazonaws.com/model/amazon.nova-lite-v1%3A0/count-tokens"

    def test_api_base_overrides_default(self):
        handler = self._make_handler()
        custom_base = "https://vpce-xxx.bedrock-runtime.us-east-1.vpce.amazonaws.com"
        url = handler.get_bedrock_count_tokens_endpoint(
            model="amazon.nova-lite-v1:0",
            aws_region_name="us-east-1",
            api_base=custom_base,
        )
        assert url == f"{custom_base}/model/amazon.nova-lite-v1%3A0/count-tokens"

    def test_aws_bedrock_runtime_endpoint_overrides_default(self):
        handler = self._make_handler()
        custom_endpoint = "https://vpce-yyy.bedrock-runtime.eu-west-1.vpce.amazonaws.com"
        url = handler.get_bedrock_count_tokens_endpoint(
            model="amazon.nova-lite-v1:0",
            aws_region_name="eu-west-1",
            aws_bedrock_runtime_endpoint=custom_endpoint,
        )
        assert url == f"{custom_endpoint}/model/amazon.nova-lite-v1%3A0/count-tokens"

    def test_api_base_takes_priority_over_aws_bedrock_runtime_endpoint(self):
        handler = self._make_handler()
        api_base = "https://api-base.example.com"
        runtime_endpoint = "https://runtime-endpoint.example.com"
        url = handler.get_bedrock_count_tokens_endpoint(
            model="amazon.nova-lite-v1:0",
            aws_region_name="us-east-1",
            api_base=api_base,
            aws_bedrock_runtime_endpoint=runtime_endpoint,
        )
        assert url == f"{api_base}/model/amazon.nova-lite-v1%3A0/count-tokens"

    def test_env_var_overrides_default(self, monkeypatch):
        monkeypatch.setenv(
            "AWS_BEDROCK_RUNTIME_ENDPOINT",
            "https://env-endpoint.bedrock-runtime.us-west-2.amazonaws.com",
        )
        handler = self._make_handler()
        url = handler.get_bedrock_count_tokens_endpoint(
            model="amazon.nova-lite-v1:0",
            aws_region_name="us-west-2",
        )
        assert url.startswith("https://env-endpoint.bedrock-runtime.us-west-2.amazonaws.com")
