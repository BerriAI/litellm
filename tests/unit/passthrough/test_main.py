import json
import logging
from collections.abc import Iterable, Mapping
from typing import Final

import httpx
import pytest
import respx
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

import litellm

from litellm._logging import verbose_logger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.vllm.passthrough.transformation import VLLMPassthroughConfig
from litellm.passthrough.main import allm_passthrough_route
from litellm.types.utils import LlmProviders
from litellm.utils import ProviderConfigManager

_API_BASE: Final = "http://vllm-upstream.test:8090"


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


def test_hosted_vllm_resolves_vllm_passthrough_config() -> None:
    cfg: Final = ProviderConfigManager.get_provider_passthrough_config(
        model="hosted_vllm/my-deployment",
        provider=LlmProviders.HOSTED_VLLM,
    )
    assert isinstance(cfg, VLLMPassthroughConfig)


@pytest.mark.asyncio
async def test_allm_passthrough_route_hosted_vllm_sends_normalized_model(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{_API_BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    client: Final = AsyncHTTPHandler()
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="v1/chat/completions",
        model="hosted_vllm/my-deployment",
        api_base=_API_BASE,
        json={
            "model": "anything",
            "messages": [{"role": "user", "content": "Hello"}],
        },
        client=client,
    )
    assert response.status_code == 200
    assert route.call_count == 1
    outbound: Final = json.loads(route.calls[0].request.content)
    assert outbound["model"] == "my-deployment"
    assert outbound["messages"] == [{"role": "user", "content": "Hello"}]


@pytest.mark.asyncio
async def test_allm_passthrough_route_hosted_vllm_sends_deployment_api_key(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(f"{_API_BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="v1/chat/completions",
        model="hosted_vllm/my-deployment",
        api_base=_API_BASE,
        api_key="sk-upstream",
        json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
        client=AsyncHTTPHandler(),
    )
    assert response.status_code == 200
    assert route.calls[0].request.headers["authorization"] == "Bearer sk-upstream"
    assert "x-api-key" not in route.calls[0].request.headers


@pytest.mark.parametrize("endpoint", ["v1/chat/completions", "chat/completions"])
@pytest.mark.asyncio
async def test_allm_passthrough_route_hosted_vllm_reaches_v1_paths_under_an_api_base_ending_in_v1(
    respx_mock: respx.MockRouter, endpoint: str
) -> None:
    route: Final = respx_mock.post(f"{_API_BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint=endpoint,
        model="hosted_vllm/my-deployment",
        api_base=f"{_API_BASE}/v1",
        api_key="sk-upstream",
        json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
        client=AsyncHTTPHandler(),
    )
    assert response.status_code == 200
    assert route.call_count == 1


@pytest.mark.asyncio
async def test_allm_passthrough_route_hosted_vllm_sends_no_auth_for_a_keyless_deployment(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VLLM_API_KEY", "sk-vllm-route-only")
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    route: Final = respx_mock.post(f"{_API_BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="v1/chat/completions",
        model="hosted_vllm/my-deployment",
        api_base=_API_BASE,
        json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
        client=AsyncHTTPHandler(),
    )
    assert response.status_code == 200
    assert "authorization" not in route.calls[0].request.headers
    assert "x-api-key" not in route.calls[0].request.headers


@pytest.mark.parametrize(
    ("vllm_api_key", "expected_authorization"),
    [("sk-vllm-env", "Bearer sk-vllm-env"), ("oidc/env/VLLM_OIDC_TOKEN", "Bearer sk-vllm-oidc")],
)
@pytest.mark.asyncio
async def test_allm_passthrough_route_keyless_hosted_vllm_without_api_base_sends_the_vllm_api_base_key(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, vllm_api_key: str, expected_authorization: str
) -> None:
    monkeypatch.setenv("VLLM_API_BASE", _API_BASE)
    monkeypatch.setenv("VLLM_API_KEY", vllm_api_key)
    monkeypatch.setenv("VLLM_OIDC_TOKEN", "sk-vllm-oidc")
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    route: Final = respx_mock.post(f"{_API_BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="v1/chat/completions",
        model="hosted_vllm/my-deployment",
        json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
        client=AsyncHTTPHandler(),
    )
    assert response.status_code == 200
    assert route.calls[0].request.headers["authorization"] == expected_authorization


@pytest.mark.parametrize(
    ("model_api_base", "vllm_api_base"), [(f"{_API_BASE}/", _API_BASE), (_API_BASE, f"{_API_BASE}/")]
)
@pytest.mark.asyncio
async def test_allm_passthrough_route_keyless_hosted_vllm_matches_the_vllm_api_base_across_a_trailing_slash(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, model_api_base: str, vllm_api_base: str
) -> None:
    monkeypatch.setenv("VLLM_API_BASE", vllm_api_base)
    monkeypatch.setenv("VLLM_API_KEY", "sk-vllm-env")
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    route: Final = respx_mock.post(url__regex=rf"^{_API_BASE}/+v1/chat/completions$").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="v1/chat/completions",
        model="hosted_vllm/my-deployment",
        api_base=model_api_base,
        json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
        client=AsyncHTTPHandler(),
    )
    assert response.status_code == 200
    assert route.calls[0].request.headers["authorization"] == "Bearer sk-vllm-env"


@pytest.mark.parametrize("vllm_api_key", ["", "oidc/google/audience"])
@pytest.mark.asyncio
async def test_allm_passthrough_route_unusable_vllm_api_key_sends_no_authorization_header(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, vllm_api_key: str
) -> None:
    monkeypatch.setenv("VLLM_API_BASE", _API_BASE)
    monkeypatch.setenv("VLLM_API_KEY", vllm_api_key)
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.delenv("HOSTED_VLLM_API_KEY", raising=False)
    route: Final = respx_mock.post(f"{_API_BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="v1/chat/completions",
        model="hosted_vllm/my-deployment",
        json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
        client=AsyncHTTPHandler(),
    )
    assert response.status_code == 200
    assert "authorization" not in route.calls[0].request.headers


@pytest.mark.parametrize(
    ("api_base", "api_key", "expected_authorization"),
    [
        (None, "sk-upstream", "Bearer sk-upstream"),
        (None, "sk-hosted-env", "Bearer sk-hosted-env"),
        (_API_BASE, "sk-hosted-env", "Bearer sk-hosted-env"),
        (None, None, "Bearer sk-hosted-env"),
    ],
)
@pytest.mark.asyncio
async def test_allm_passthrough_route_hosted_vllm_on_the_vllm_api_base_sends_its_own_resolved_key(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    api_base: str | None,
    api_key: str | None,
    expected_authorization: str,
) -> None:
    monkeypatch.setenv("VLLM_API_BASE", _API_BASE)
    monkeypatch.setenv("VLLM_API_KEY", "sk-vllm-env")
    monkeypatch.delenv("HOSTED_VLLM_API_BASE", raising=False)
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", "sk-hosted-env")
    route: Final = respx_mock.post(f"{_API_BASE}/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"ok": True})
    )
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="v1/chat/completions",
        model="hosted_vllm/my-deployment",
        api_base=api_base,
        api_key=api_key,
        json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
        client=AsyncHTTPHandler(),
    )
    assert response.status_code == 200
    assert route.calls[0].request.headers["authorization"] == expected_authorization


@pytest.mark.parametrize(
    ("model", "pinned_profile_id", "forwarded_profile_id"),
    [
        ("azure_ai/claude-sonnet-5-5", "uprof_pin", "uprof_pin"),
        ("azure_ai/gpt-5", "uprof_pin", "uprof_caller"),
        ("azure_ai/claude-sonnet-5-5", None, "uprof_caller"),
        ("azure_ai/gpt-5", None, "uprof_caller"),
        ("hosted_vllm/claude-sonnet-5-5", "uprof_pin", "uprof_caller"),
        ("azure_ai/claude-unlisted-deployment", "uprof_pin", "uprof_caller"),
    ],
    ids=[
        "claude_pin",
        "other_model_pin",
        "claude_no_pin",
        "other_model_no_pin",
        "other_provider_pin",
        "unmapped_claude_name_pin",
    ],
)
@pytest.mark.asyncio
async def test_allm_passthrough_route_puts_a_pin_over_the_x_pass_user_profile_id_for_flagged_models_only(
    respx_mock: respx.MockRouter, model: str, pinned_profile_id: str | None, forwarded_profile_id: str
) -> None:
    upstream: Final = respx_mock.route(host="example.services.ai.azure.com").respond(json={"ok": True})

    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="chat/completions",
        model=model,
        api_base="https://example.services.ai.azure.com/models",
        api_key="sk-foundry",
        request_headers={"content-type": "application/json", "X-Pass-Anthropic-User-Profile-Id": "uprof_caller"},
        json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
        client=AsyncHTTPHandler(),
        anthropic_user_profile_id_pin=pinned_profile_id,
    )

    assert response.status_code == 200
    assert upstream.calls.last.request.headers.get_list("anthropic-user-profile-id") == [forwarded_profile_id]


@pytest.mark.parametrize(
    ("model_info", "forwarded_profile_id"),
    [({"base_model": "azure_ai/claude-sonnet-5-5"}, "uprof_pin"), ({}, "uprof_caller")],
    ids=["base_model_flagged", "no_base_model"],
)
@pytest.mark.asyncio
async def test_allm_passthrough_route_pins_an_unlisted_claude_whose_base_model_the_cost_map_flags(
    respx_mock: respx.MockRouter, model_info: dict[str, str], forwarded_profile_id: str
) -> None:
    upstream: Final = respx_mock.route(host="example.services.ai.azure.com").respond(json={"ok": True})

    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="chat/completions",
        model="azure_ai/claude-unlisted-deployment",
        api_base="https://example.services.ai.azure.com/models",
        api_key="sk-foundry",
        request_headers={"content-type": "application/json", "X-Pass-Anthropic-User-Profile-Id": "uprof_caller"},
        json={"model": "anything", "messages": [{"role": "user", "content": "Hello"}]},
        client=AsyncHTTPHandler(),
        anthropic_user_profile_id_pin="uprof_pin",
        model_info=model_info,
    )

    assert response.status_code == 200
    assert upstream.calls.last.request.headers.get_list("anthropic-user-profile-id") == [forwarded_profile_id]


_BEDROCK_INVOKE_REPLY: Final = {
    "id": "msg_bedrock",
    "type": "message",
    "role": "assistant",
    "model": "claude",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 5, "output_tokens": 1},
}
_BEDROCK_CONVERSE_REPLY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
}


@pytest.mark.parametrize(
    ("action", "body", "reply"),
    [
        (
            "invoke",
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "Hi"}],
            },
            _BEDROCK_INVOKE_REPLY,
        ),
        ("converse", {"messages": [{"role": "user", "content": [{"text": "Hi"}]}]}, _BEDROCK_CONVERSE_REPLY),
    ],
)
@pytest.mark.asyncio
async def test_allm_passthrough_route_bedrock_sends_non_ascii_x_pass_headers_as_utf8_text(
    action: str, body: dict[str, object], reply: dict[str, object]
) -> None:
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint=f"/model/us.anthropic.claude-haiku-5-5/{action}",
        model="bedrock/us.anthropic.claude-haiku-5-5",
        json=body,
        request_headers={
            "x-pass-X-Label": "café ☕",
            "x-pass-X-Name": "José",
            "x-pass-X-Mojibake-Label": "Ã©",
        },
        client=AsyncHTTPHandler(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply))),
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-east-1",
    )

    assert response.status_code == 200
    expected: Final = {"x-label": "café ☕", "x-name": "José", "x-mojibake-label": "Ã©"}
    assert {(name.encode(), text.encode()) for name, text in expected.items()} <= set(response.request.headers.raw)


class _AwsSigV4(SigV4Auth):
    def __init__(self, received: Mapping[str, str]) -> None:
        super().__init__(Credentials("<AWS_ACCESS_KEY_ID>", "<AWS_SECRET_ACCESS_KEY>"), "bedrock", "us-east-1")
        self._received = received

    # Live Bedrock us-east-1 on 2026-12-08 answered 200 to "voilà", "Россия" and "你好" signed with only ASCII whitespace
    # trimmed and 403 InvalidSignatureException to the same values signed with botocore's str.split() trim
    def canonical_headers(self, headers_to_sign: Iterable[str]) -> str:
        return "\n".join(
            f"{name}:{b' '.join(self._received[name].encode('latin-1').split()).decode('latin-1')}"
            for name in sorted(set(headers_to_sign))
        )


def _signature_aws_computes_for(request: httpx.Request) -> str:
    signed_names: Final = request.headers["authorization"].partition("SignedHeaders=")[2].partition(",")[0].split(";")
    # AWS reads header bytes as ISO-8859-1 when it checks SigV4: live Bedrock us-east-1 on 2026-12-08 accepted a
    # UTF-8 metadata header signed as its latin-1 text and answered 403 SignatureDoesNotMatch when signed as UTF-8 text
    received: Final = {name.decode().lower(): value.decode("latin-1") for name, value in request.headers.raw}
    aws_request: Final = AWSRequest(
        method=request.method,
        url=str(request.url),
        data=request.content,
        headers={name: received[name] for name in signed_names},
    )
    aws_request.context["timestamp"] = received["x-amz-date"]
    signer: Final = _AwsSigV4(received)
    return signer.signature(signer.string_to_sign(aws_request, signer.canonical_request(aws_request)), aws_request)


@pytest.mark.parametrize("caller_value", ['{"team":"José"}', "voilà", "Россия", "Å"])
@pytest.mark.asyncio
async def test_allm_passthrough_route_bedrock_signs_a_non_ascii_signed_header_as_aws_reads_it(
    caller_value: str,
) -> None:
    response: Final = await allm_passthrough_route(
        method="POST",
        endpoint="/model/us.anthropic.claude-haiku-5-5/converse",
        model="bedrock/us.anthropic.claude-haiku-5-5",
        json={"messages": [{"role": "user", "content": [{"text": "Hi"}]}]},
        request_headers={"x-pass-X-Amzn-Bedrock-Trace-Label": caller_value},
        client=AsyncHTTPHandler(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=_BEDROCK_CONVERSE_REPLY))
        ),
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
        aws_region_name="us-east-1",
    )

    sent: Final = response.request
    assert response.status_code == 200
    assert (b"x-amzn-bedrock-trace-label", caller_value.encode()) in sent.headers.raw
    assert "x-amzn-bedrock-trace-label" in sent.headers["authorization"]
    assert sent.headers["authorization"].endswith(f"Signature={_signature_aws_computes_for(sent)}")


class _LogMessages(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: tuple[str, ...] = ()

    def emit(self, record: logging.LogRecord) -> None:
        self.messages = (*self.messages, record.getMessage())


@pytest.mark.asyncio
async def test_allm_passthrough_route_debug_log_shows_non_ascii_header_text_on_one_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log: Final = _LogMessages()
    verbose_logger.addHandler(log)
    caplog.set_level(logging.DEBUG, logger=verbose_logger.name)
    try:
        await allm_passthrough_route(
            method="POST",
            endpoint="/model/us.anthropic.claude-haiku-5-5/converse",
            model="bedrock/us.anthropic.claude-haiku-5-5",
            json={"messages": [{"role": "user", "content": [{"text": "Hi"}]}]},
            request_headers={
                "x-pass-X-Label": "Åsa voilà",
                "x-pass-X-Latin1-Label": "line\x85break",
                "x-pass-X-Tabbed": "a\tb",
            },
            client=AsyncHTTPHandler(
                transport=httpx.MockTransport(lambda request: httpx.Response(200, json=_BEDROCK_CONVERSE_REPLY))
            ),
            aws_access_key_id="<AWS_ACCESS_KEY_ID>",
            aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
            aws_region_name="us-east-1",
        )
    finally:
        verbose_logger.removeHandler(log)

    request_lines: Final = [message for message in log.messages if "Request Sent from LiteLLM" in message]
    assert len(request_lines) == 1
    assert "-H 'x-label: Åsa voilà'" in request_lines[0]
    assert "-H 'x-latin1-label: line\\x85break'" in request_lines[0]
    assert "-H 'x-tabbed: a\tb'" in request_lines[0]
    assert not {"\x85", "\xa0"} & set(request_lines[0])
