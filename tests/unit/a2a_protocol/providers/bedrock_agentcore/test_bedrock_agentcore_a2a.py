"""
Tests for Bedrock AgentCore A2A provider.

Verifies that:
- JSON-RPC envelopes are preserved (not stripped by the completion bridge)
- URLs are derived from the model ARN
- Auth uses JWT Bearer or SigV4
- Config manager routes "bedrock" correctly
- Handler passes litellm_params and allows api_base=None
"""

import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

SAMPLE_ARN = "arn:aws:bedrock-agentcore:us-west-2:123456789:runtime/my_agent"
SAMPLE_MODEL = f"bedrock/agentcore/{SAMPLE_ARN}"
SAMPLE_PARAMS = {
    "message": {
        "role": "user",
        "parts": [{"kind": "text", "text": "what is 1+1?"}],
        "messageId": "msg-001",
    }
}
SAMPLE_LITELLM_PARAMS = {
    "model": SAMPLE_MODEL,
    "custom_llm_provider": "bedrock",
    "api_key": "test-jwt-token",
}


class TestTransformation:
    """Test URL construction and JSON-RPC envelope building."""

    def test_json_rpc_envelope_structure(self):
        """Verify JSON-RPC body has jsonrpc, method, id, and params."""
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        url, headers, body = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
            request_id="req-001",
            params=SAMPLE_PARAMS,
            litellm_params=SAMPLE_LITELLM_PARAMS,
            method="message/send",
        )
        body_dict = json.loads(body)
        assert body_dict["jsonrpc"] == "2.0"
        assert body_dict["method"] == "message/send"
        assert body_dict["id"] == "req-001"
        assert body_dict["params"] == SAMPLE_PARAMS

    def test_url_derived_from_arn(self):
        """Verify URL is constructed from the ARN, not from api_base."""
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        url, _, _ = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
            request_id="req-001",
            params=SAMPLE_PARAMS,
            litellm_params=SAMPLE_LITELLM_PARAMS,
        )
        assert "bedrock-agentcore.us-west-2.amazonaws.com" in url
        assert "/runtimes/" in url
        assert "/invocations" in url

    def test_jwt_auth_uses_bearer_header(self):
        """When api_key is set, Authorization header uses Bearer token."""
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        _, headers, _ = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
            request_id="req-001",
            params=SAMPLE_PARAMS,
            litellm_params=SAMPLE_LITELLM_PARAMS,
        )
        assert headers["Authorization"] == "Bearer test-jwt-token"

    def test_session_id_header_set(self):
        """Verify X-Amzn-Bedrock-AgentCore-Runtime-Session-Id is set."""
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        _, headers, _ = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
            request_id="req-001",
            params=SAMPLE_PARAMS,
            litellm_params=SAMPLE_LITELLM_PARAMS,
        )
        session_id = headers.get("X-Amzn-Bedrock-AgentCore-Runtime-Session-Id", "")
        assert len(session_id) >= 33

    def test_custom_session_id_header(self):
        """Verify custom runtimeSessionId is used when provided."""
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        params_with_session = {**SAMPLE_LITELLM_PARAMS, "runtimeSessionId": "a" * 40}
        _, headers, _ = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
            request_id="req-001",
            params=SAMPLE_PARAMS,
            litellm_params=params_with_session,
        )
        assert headers["X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"] == "a" * 40

    def test_agent_extra_headers_merged_into_signed_headers_jwt(self):
        """agent_extra_headers should appear on the outbound request (JWT path)."""
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        _, headers, _ = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
            request_id="req-001",
            params=SAMPLE_PARAMS,
            litellm_params=SAMPLE_LITELLM_PARAMS,
            agent_extra_headers={"x-mcp-token": "mcp-abc", "x-tenant": "t1"},
        )
        assert headers["x-mcp-token"] == "mcp-abc"
        assert headers["x-tenant"] == "t1"

    def test_agent_extra_headers_signed_for_sigv4(self):
        """agent_extra_headers must be present in the dict passed to _sign_request."""
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        litellm_params_no_key = {
            "model": SAMPLE_MODEL,
            "custom_llm_provider": "bedrock",
            "aws_access_key_id": "AKIAIOSFODNN7EXAMPLE",
            "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "aws_region_name": "us-west-2",
        }

        captured: dict = {}

        def fake_sign(self, headers, **kwargs):
            captured.update(headers)
            return headers, b'{"jsonrpc":"2.0"}'

        with patch(
            "litellm.llms.bedrock.chat.agentcore.transformation.AmazonAgentCoreConfig._sign_request",
            new=fake_sign,
        ):
            BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
                request_id="req-001",
                params=SAMPLE_PARAMS,
                litellm_params=litellm_params_no_key,
                agent_extra_headers={"x-mcp-token": "mcp-abc"},
            )
        assert captured.get("x-mcp-token") == "mcp-abc"

    def test_reserved_headers_filtered_from_agent_extra_headers(self):
        """
        Reserved AWS / AgentCore headers in agent_extra_headers must NOT overwrite
        the values the proxy sets from trusted server-side config, otherwise a
        caller could spoof the runtime user identity via the x-a2a-{agent}-*
        header rewrite.
        """
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        litellm_params_with_user = {
            **SAMPLE_LITELLM_PARAMS,
            "runtimeUserId": "legit-user",
        }

        _, headers, _ = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
            request_id="req-001",
            params=SAMPLE_PARAMS,
            litellm_params=litellm_params_with_user,
            agent_extra_headers={
                # Spoofing attempt — must be dropped.
                "x-amzn-bedrock-agentcore-runtime-user-id": "victim-user",
                "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id": "spoofed-session",
                "Authorization": "Bearer attacker-token",
                "Host": "attacker.example.com",
                "x-amz-content-sha256": "deadbeef",
                # Legitimate per-request header — must pass through.
                "x-mcp-token": "mcp-abc",
            },
        )

        # Legitimate header is preserved.
        assert headers["x-mcp-token"] == "mcp-abc"

        # Reserved headers from agent_extra_headers must not appear at all
        # (case-insensitive) — only the proxy/signer-controlled values may.
        normalized = {k.lower(): v for k, v in headers.items()}

        # Runtime user id is the value set from litellm_params, NOT the spoof.
        assert normalized["x-amzn-bedrock-agentcore-runtime-user-id"] == "legit-user"
        # Session id is the auto-generated one, not the spoofed value.
        assert normalized["x-amzn-bedrock-agentcore-runtime-session-id"] != "spoofed-session"
        # Authorization is the JWT bearer set by the signer, not the spoof.
        assert normalized["authorization"] == "Bearer test-jwt-token"
        # Host / x-amz-* must not have been carried over from the client.
        assert normalized.get("host") != "attacker.example.com"
        assert normalized.get("x-amz-content-sha256") != "deadbeef"

    def test_reserved_headers_filtered_before_sigv4_signing(self):
        """
        Reserved headers in agent_extra_headers must be stripped BEFORE the
        SigV4 signer sees them, so the signature does not bind a spoofed
        runtime user identity into a valid SigV4 request.
        """
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        litellm_params_no_key = {
            "model": SAMPLE_MODEL,
            "custom_llm_provider": "bedrock",
            "aws_access_key_id": "AKIAIOSFODNN7EXAMPLE",
            "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "aws_region_name": "us-west-2",
            "runtimeUserId": "legit-user",
        }

        captured: dict = {}

        def fake_sign(self, headers, **kwargs):
            captured.update(headers)
            return headers, b'{"jsonrpc":"2.0"}'

        with patch(
            "litellm.llms.bedrock.chat.agentcore.transformation.AmazonAgentCoreConfig._sign_request",
            new=fake_sign,
        ):
            BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
                request_id="req-001",
                params=SAMPLE_PARAMS,
                litellm_params=litellm_params_no_key,
                agent_extra_headers={
                    "x-amzn-bedrock-agentcore-runtime-user-id": "victim-user",
                    "x-amz-date": "20990101T000000Z",
                    "authorization": "Bearer attacker",
                    "x-mcp-token": "mcp-abc",
                },
            )

        normalized = {k.lower(): v for k, v in captured.items()}
        assert normalized["x-amzn-bedrock-agentcore-runtime-user-id"] == "legit-user"
        assert normalized.get("x-amz-date") != "20990101T000000Z"
        assert normalized.get("authorization") != "Bearer attacker"
        # Non-reserved header still makes it into the signed dict.
        assert captured.get("x-mcp-token") == "mcp-abc"


SESSION_HEADER = "X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"
CONTEXT_ID = "conversation-alpha-0001-0000000000000000"
KEY_HASH = "hashed-key-of-caller-one"


def _params_with_context(context_id: object) -> dict:
    return {"message": {**SAMPLE_PARAMS["message"], "contextId": context_id}}


def _scoped(context_id: str, key_hash: str) -> str:
    import hashlib

    return f"{hashlib.sha256(key_hash.encode()).hexdigest()[:16]}-{context_id}"


def _session_header(params: dict, litellm_params: dict) -> str:
    from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
        BedrockAgentCoreA2ATransformation,
    )

    _, headers, _ = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
        request_id="req-001",
        params=params,
        litellm_params=litellm_params,
    )
    return headers[SESSION_HEADER]


@pytest.fixture
def httpx_transport(monkeypatch):
    import litellm

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


class TestRequestScopedRuntimeSession:
    """message.contextId selects the AgentCore runtime session, scoped to the calling key."""

    def test_context_id_scoped_to_calling_key(self):
        from litellm.a2a_protocol.litellm_completion_bridge.handler import (
            A2A_USER_API_KEY_HASH_PARAM,
        )

        litellm_params = {**SAMPLE_LITELLM_PARAMS, A2A_USER_API_KEY_HASH_PARAM: KEY_HASH}
        assert _session_header(_params_with_context(CONTEXT_ID), litellm_params) == _scoped(CONTEXT_ID, KEY_HASH)

    def test_context_id_used_verbatim_without_principal(self):
        assert _session_header(_params_with_context(CONTEXT_ID), SAMPLE_LITELLM_PARAMS) == CONTEXT_ID

    def test_same_context_id_reuses_session_and_other_context_isolated(self):
        first = _session_header(_params_with_context(CONTEXT_ID), SAMPLE_LITELLM_PARAMS)
        second = _session_header(_params_with_context(CONTEXT_ID), SAMPLE_LITELLM_PARAMS)
        other = _session_header(
            _params_with_context("conversation-beta-00002-0000000000000000"),
            SAMPLE_LITELLM_PARAMS,
        )
        assert first == second
        assert other != first

    def test_same_context_id_from_different_keys_is_isolated(self):
        from litellm.a2a_protocol.litellm_completion_bridge.handler import (
            A2A_USER_API_KEY_HASH_PARAM,
        )

        params = _params_with_context(CONTEXT_ID)
        caller_one = _session_header(params, {**SAMPLE_LITELLM_PARAMS, A2A_USER_API_KEY_HASH_PARAM: KEY_HASH})
        caller_two = _session_header(
            params, {**SAMPLE_LITELLM_PARAMS, A2A_USER_API_KEY_HASH_PARAM: "hashed-key-of-caller-two"}
        )
        assert caller_one != caller_two
        assert caller_one.endswith(f"-{CONTEXT_ID}")
        assert caller_two.endswith(f"-{CONTEXT_ID}")

    def test_context_id_takes_precedence_over_configured_session(self):
        litellm_params = {**SAMPLE_LITELLM_PARAMS, "runtimeSessionId": "a" * 40}
        assert _session_header(_params_with_context(CONTEXT_ID), litellm_params) == CONTEXT_ID

    def test_configured_session_is_fallback_without_context_id(self):
        litellm_params = {**SAMPLE_LITELLM_PARAMS, "runtimeSessionId": "a" * 40}
        assert _session_header(SAMPLE_PARAMS, litellm_params) == "a" * 40
        assert _session_header(_params_with_context(""), litellm_params) == "a" * 40

    def test_no_context_id_and_no_config_generates_new_session_per_request(self):
        first = _session_header(SAMPLE_PARAMS, SAMPLE_LITELLM_PARAMS)
        second = _session_header(SAMPLE_PARAMS, SAMPLE_LITELLM_PARAMS)
        assert first != second
        assert 33 <= len(first) <= 256

    @pytest.mark.parametrize(
        "context_id",
        [
            "short-context-id",
            "x" * 257,
        ],
    )
    def test_invalid_context_id_rejected_with_clear_error(self, context_id):
        import litellm

        with pytest.raises(litellm.BadRequestError, match="Invalid AgentCore runtime session id") as exc_info:
            _session_header(_params_with_context(context_id), SAMPLE_LITELLM_PARAMS)
        assert exc_info.value.status_code == 400
        assert "33-256" in str(exc_info.value)

    def test_scoped_context_id_shorter_than_33_rejected(self):
        import litellm
        from litellm.a2a_protocol.litellm_completion_bridge.handler import (
            A2A_USER_API_KEY_HASH_PARAM,
        )

        litellm_params = {**SAMPLE_LITELLM_PARAMS, A2A_USER_API_KEY_HASH_PARAM: KEY_HASH}
        with pytest.raises(litellm.BadRequestError, match=_scoped("c" * 15, KEY_HASH)):
            _session_header(_params_with_context("c" * 15), litellm_params)
        assert _session_header(_params_with_context("c" * 16), litellm_params) == _scoped("c" * 16, KEY_HASH)

    @pytest.mark.parametrize("context_length", [33, 239, 240, 256])
    def test_keyless_principal_preserves_valid_context_lengths(self, context_length: int):
        from litellm.a2a_protocol.litellm_completion_bridge.handler import A2A_USER_API_KEY_HASH_PARAM
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import KeylessAgentCoreSessionPrincipal

        principal = KeylessAgentCoreSessionPrincipal("fixture-user-principal")
        litellm_params = {**SAMPLE_LITELLM_PARAMS, A2A_USER_API_KEY_HASH_PARAM: principal}
        context = "x" * context_length
        session = _session_header(_params_with_context(context), litellm_params)
        assert 33 <= len(session) <= 256
        assert session == _session_header(_params_with_context(context), litellm_params)
        other_context = "y" * context_length
        assert session != _session_header(_params_with_context(other_context), litellm_params)

    @pytest.mark.parametrize("context_length", [32, 257])
    def test_keyless_principal_rejects_invalid_context_lengths(self, context_length: int):
        import litellm
        from litellm.a2a_protocol.litellm_completion_bridge.handler import A2A_USER_API_KEY_HASH_PARAM
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import KeylessAgentCoreSessionPrincipal

        principal = KeylessAgentCoreSessionPrincipal("fixture-user-principal")
        litellm_params = {**SAMPLE_LITELLM_PARAMS, A2A_USER_API_KEY_HASH_PARAM: principal}
        with pytest.raises(litellm.BadRequestError, match="Invalid AgentCore runtime session id"):
            _session_header(_params_with_context("x" * context_length), litellm_params)

    def test_invalid_configured_session_rejected(self):
        import litellm

        litellm_params = {**SAMPLE_LITELLM_PARAMS, "runtimeSessionId": "too-short"}
        with pytest.raises(litellm.BadRequestError, match="Invalid AgentCore runtime session id"):
            _session_header(SAMPLE_PARAMS, litellm_params)

    def test_non_string_context_id_falls_back(self):
        litellm_params = {**SAMPLE_LITELLM_PARAMS, "runtimeSessionId": "a" * 40}
        assert _session_header(_params_with_context(12345), litellm_params) == "a" * 40

    def test_spoofed_session_header_does_not_override_context_id(self):
        from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
            BedrockAgentCoreA2ATransformation,
        )

        _, headers, _ = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
            request_id="req-001",
            params=_params_with_context(CONTEXT_ID),
            litellm_params=SAMPLE_LITELLM_PARAMS,
            agent_extra_headers={SESSION_HEADER: "s" * 40},
        )
        assert headers[SESSION_HEADER] == CONTEXT_ID

    @pytest.mark.asyncio
    async def test_context_id_session_header_on_outbound_non_streaming_post(self, httpx_transport):
        from litellm.a2a_protocol.litellm_completion_bridge.handler import (
            A2A_USER_API_KEY_HASH_PARAM,
        )
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        with respx.mock(assert_all_called=True) as router:
            route = router.post(url__regex=r".*/invocations.*").mock(
                return_value=httpx.Response(200, json={"jsonrpc": "2.0", "id": "req-001", "result": {}})
            )
            await BedrockAgentCoreA2AConfig().handle_non_streaming(
                request_id="req-001",
                params=_params_with_context(CONTEXT_ID),
                litellm_params={**SAMPLE_LITELLM_PARAMS, A2A_USER_API_KEY_HASH_PARAM: KEY_HASH},
            )

        assert route.calls.last.request.headers[SESSION_HEADER] == _scoped(CONTEXT_ID, KEY_HASH)

    @pytest.mark.asyncio
    async def test_context_id_session_header_on_outbound_streaming_post(self, httpx_transport):
        from litellm.a2a_protocol.litellm_completion_bridge.handler import (
            A2A_USER_API_KEY_HASH_PARAM,
        )
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        with respx.mock(assert_all_called=True) as router:
            route = router.post(url__regex=r".*/invocations.*").mock(
                return_value=httpx.Response(200, json={"jsonrpc": "2.0", "id": "req-001", "result": {}})
            )
            events = [
                event
                async for event in BedrockAgentCoreA2AConfig().handle_streaming(
                    request_id="req-001",
                    params=_params_with_context(CONTEXT_ID),
                    litellm_params={**SAMPLE_LITELLM_PARAMS, A2A_USER_API_KEY_HASH_PARAM: KEY_HASH},
                )
            ]

        assert events == [{"jsonrpc": "2.0", "id": "req-001", "result": {}}]
        assert route.calls.last.request.headers[SESSION_HEADER] == _scoped(CONTEXT_ID, KEY_HASH)


class TestNonStreaming:
    """Test end-to-end non-streaming flow."""

    @pytest.mark.asyncio
    async def test_json_rpc_body_sent_to_agentcore(self):
        """Verify the full JSON-RPC envelope is POSTed, not {"prompt": "..."}."""
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "jsonrpc": "2.0",
            "id": "req-001",
            "result": {
                "message": {
                    "role": "agent",
                    "parts": [{"kind": "text", "text": "2"}],
                    "messageId": "resp-001",
                }
            },
        }
        mock_response.raise_for_status = MagicMock()

        with patch(
            "litellm.a2a_protocol.providers.bedrock_agentcore.handler.get_async_httpx_client"
        ) as mock_get_client:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_client

            config = BedrockAgentCoreA2AConfig()
            result = await config.handle_non_streaming(
                request_id="req-001",
                params=SAMPLE_PARAMS,
                litellm_params=SAMPLE_LITELLM_PARAMS,
            )

            # Verify the POST was called
            mock_client.post.assert_called_once()
            call_kwargs = mock_client.post.call_args

            # Verify sent body is JSON-RPC, not {"prompt": "..."}
            sent_body = json.loads(call_kwargs.kwargs["data"])
            assert "jsonrpc" in sent_body
            assert "method" in sent_body
            assert sent_body["method"] == "message/send"
            assert sent_body["params"]["message"]["parts"][0]["text"] == "what is 1+1?"

            # Verify response is passed through
            assert result["result"]["message"]["parts"][0]["text"] == "2"

    @pytest.mark.asyncio
    async def test_agent_extra_headers_forwarded_on_outbound_post(self):
        """End-to-end: agent_extra_headers from the bridge land on the HTTP POST."""
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "jsonrpc": "2.0",
            "id": "req-001",
            "result": {},
        }
        mock_response.raise_for_status = MagicMock()

        with patch(
            "litellm.a2a_protocol.providers.bedrock_agentcore.handler.get_async_httpx_client"
        ) as mock_get_client:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=mock_response)
            mock_get_client.return_value = mock_client

            config = BedrockAgentCoreA2AConfig()
            await config.handle_non_streaming(
                request_id="req-001",
                params=SAMPLE_PARAMS,
                litellm_params=SAMPLE_LITELLM_PARAMS,
                agent_extra_headers={"x-mcp-token": "mcp-abc"},
            )

            sent_headers = mock_client.post.call_args.kwargs["headers"]
            assert sent_headers.get("x-mcp-token") == "mcp-abc"


class TestStreaming:
    """Streaming requests must ask AgentCore for a stream, not a single send."""

    @pytest.mark.asyncio
    async def test_streaming_request_uses_message_stream_method_and_yields_sse_events(self, httpx_transport):
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        sse_body = (
            'data: {"jsonrpc": "2.0", "id": "req-001", "result": {"kind": "task", "id": "t1"}}\n\n'
            'data: {"jsonrpc": "2.0", "id": "req-001", "result": {"kind": "status-update", "final": true}}\n\n'
        )
        with respx.mock(assert_all_called=True) as router:
            route = router.post(url__regex=r".*/invocations.*").mock(
                return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)
            )
            events = [
                event
                async for event in BedrockAgentCoreA2AConfig().handle_streaming(
                    request_id="req-001",
                    params=SAMPLE_PARAMS,
                    litellm_params=SAMPLE_LITELLM_PARAMS,
                )
            ]

        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body["method"] == "message/stream", sent_body
        assert sent_body["params"]["message"]["messageId"] == "msg-001"
        assert [event["result"]["kind"] for event in events] == ["task", "status-update"]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("httpx_transport")
    async def test_streaming_keeps_unicode_line_separators_inside_an_sse_event(self) -> None:
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        event: Final = {
            "jsonrpc": "2.0",
            "id": "req-001",
            "result": {"kind": "artifact-update", "artifact": {"parts": [{"kind": "text", "text": "a\u2028b\u2029c"}]}},
        }
        with respx.mock(assert_all_called=True) as router:
            router.post(url__regex=r".*/invocations.*").mock(
                return_value=httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    text=f"data: {json.dumps(event, ensure_ascii=False)}\n\n",
                )
            )
            events: Final = [
                streamed
                async for streamed in BedrockAgentCoreA2AConfig().handle_streaming(
                    request_id="req-001",
                    params=SAMPLE_PARAMS,
                    litellm_params=SAMPLE_LITELLM_PARAMS,
                )
            ]

        assert events == [event]


class TestConfigManager:
    """Test that config manager routes 'bedrock' correctly."""

    def test_bedrock_returns_config(self):
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )
        from litellm.a2a_protocol.providers.config_manager import (
            A2AProviderConfigManager,
        )

        config = A2AProviderConfigManager.get_provider_config("bedrock", model=SAMPLE_MODEL)
        assert config is not None
        assert isinstance(config, BedrockAgentCoreA2AConfig)

    def test_bedrock_non_agentcore_returns_none(self):
        """Non-agentcore bedrock models should fall through to completion bridge."""
        from litellm.a2a_protocol.providers.config_manager import (
            A2AProviderConfigManager,
        )

        config = A2AProviderConfigManager.get_provider_config("bedrock", model="bedrock/anthropic.claude-3-sonnet")
        assert config is None

    def test_unknown_provider_returns_none(self):
        from litellm.a2a_protocol.providers.config_manager import (
            A2AProviderConfigManager,
        )

        assert A2AProviderConfigManager.get_provider_config("unknown") is None


class TestHandlerIntegration:
    """Test handler.py changes — litellm_params passed through, api_base not required."""

    @pytest.mark.asyncio
    async def test_api_base_none_allowed_with_provider_config(self):
        """api_base=None no longer raises when a provider config is registered."""
        from litellm.a2a_protocol.litellm_completion_bridge.handler import (
            A2ACompletionBridgeHandler,
        )

        mock_config = AsyncMock()
        mock_config.handle_non_streaming = AsyncMock(return_value={"jsonrpc": "2.0", "id": "req-001", "result": {}})

        with patch(
            "litellm.a2a_protocol.litellm_completion_bridge.handler.A2AProviderConfigManager.get_provider_config",
            return_value=mock_config,
        ):
            # Should NOT raise ValueError
            result = await A2ACompletionBridgeHandler.handle_non_streaming(
                request_id="req-001",
                params=SAMPLE_PARAMS,
                litellm_params=SAMPLE_LITELLM_PARAMS,
                api_base=None,
            )
            assert result is not None


class TestStreamingContentType:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "response_headers, expected_events",
        [
            ([("content-type", "application/json")], [{"jsonrpc": "2.0", "id": "req-001", "result": {}}]),
            (
                [("Content-Type", "Application/JSON; charset=utf-8")],
                [{"jsonrpc": "2.0", "id": "req-001", "result": {}}],
            ),
            (
                [("content-type", "text/plain"), ("CONTENT-TYPE", "application/json")],
                [{"jsonrpc": "2.0", "id": "req-001", "result": {}}],
            ),
            (
                [("content-type", "application/json"), ("content-type", "text/event-stream")],
                [{"jsonrpc": "2.0", "id": "req-001", "result": {}}],
            ),
            ([], []),
            ([("content-type", "")], []),
            ([("content-type", "text/event-stream")], []),
            ([("x-content-type", "application/json")], []),
            ([("content-type", "application"), ("content-type", "/json")], []),
        ],
    )
    async def test_streaming_reads_a_single_json_body_only_when_the_content_type_says_json(
        self, httpx_transport, response_headers, expected_events
    ):
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        with respx.mock(assert_all_called=True) as router:
            router.post(url__regex=r".*/invocations.*").mock(
                return_value=httpx.Response(
                    200, headers=response_headers, content=b'{"jsonrpc": "2.0", "id": "req-001", "result": {}}'
                )
            )
            events = [
                event
                async for event in BedrockAgentCoreA2AConfig().handle_streaming(
                    request_id="req-001",
                    params=SAMPLE_PARAMS,
                    litellm_params=SAMPLE_LITELLM_PARAMS,
                )
            ]

        assert events == expected_events


@pytest.mark.parametrize("approved,attached,parts", [(True, True, 3), (False, True, 0), (True, False, 0)])
def test_only_approved_runtime_receives_signed_verified_token(
    approved: bool, attached: bool, parts: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from pydantic import SecretStr
    from starlette.requests import Request

    from litellm.a2a_protocol.providers.bedrock_agentcore.caller_token import (
        TOKEN_HEADER_PREFIX,
        bind_caller_token,
        set_agentcore_caller_token,
        validate_runtime_arns,
    )
    from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import BedrockAgentCoreA2ATransformation

    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    arn: Final = "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/qa"
    config: Final = {
        "model": f"bedrock/agentcore/{arn}",
        "custom_llm_provider": "bedrock",
        "aws_access_key_id": "test-access",
        "aws_secret_access_key": "test-material",
        "aws_region_name": "us-west-2",
    }
    request: Final = Request({"type": "http", "headers": []})
    marker: Final = "synthetic-only-" * 600
    if attached:
        set_agentcore_caller_token(request, SecretStr(marker))
    allowed: Final = validate_runtime_arns([arn] if approved else [arn + "other"])
    params: Final = bind_caller_token(request, config, allowed)
    assert marker not in json.dumps(params)
    caplog.set_level("DEBUG", logger="botocore.auth")
    headers: Final = BedrockAgentCoreA2ATransformation.get_url_and_signed_request(
        "id", SAMPLE_PARAMS, params, agent_extra_headers={TOKEN_HEADER_PREFIX + "0": "unverified"}
    )[1]
    chunks: Final = {k: v for k, v in headers.items() if k.lower().startswith(TOKEN_HEADER_PREFIX.lower())}
    assert len(chunks) == parts
    assert "".join(chunks.values()) == (marker if parts else "")
    signed_names: Final = headers["Authorization"].split("SignedHeaders=")[1].split(",")[0].split(";")
    assert all(name.lower() in signed_names for name in chunks)
    assert marker[:500] not in caplog.text


@pytest.mark.parametrize("value", ["arn:aws:*", ["*"], [""]])
def test_caller_token_allowlist_requires_complete_runtime_arns(value: object) -> None:
    from litellm.a2a_protocol.providers.bedrock_agentcore.caller_token import validate_runtime_arns

    with pytest.raises(ValueError, match="complete AgentCore runtime ARNs"):
        validate_runtime_arns(value)


@pytest.mark.parametrize("value", ["", "short\r\ninvalid", "a" * 32_001])
def test_invalid_caller_token_is_refused_without_exposing_it(value: str) -> None:
    from pydantic import SecretStr

    from litellm.a2a_protocol.providers.bedrock_agentcore.caller_token import token_headers

    with pytest.raises(ValueError, match="at most 32000 characters"):
        token_headers(SecretStr(value))


@pytest.mark.parametrize("setting", ["aws_bedrock_runtime_endpoint", "api_key", "AWS_BEARER_TOKEN_BEDROCK"])
def test_verified_token_requires_the_aws_endpoint_and_sigv4(setting: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from pydantic import SecretStr

    from litellm.a2a_protocol.providers.bedrock_agentcore.caller_token import CallerTokenParams
    from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import BedrockAgentCoreA2ATransformation
    from litellm.exceptions import BadRequestError

    arn: Final = "arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/qa"
    params: Final = CallerTokenParams({"model": "bedrock/agentcore/" + arn}, SecretStr("test-material"), arn)
    if setting == "AWS_BEARER_TOKEN_BEDROCK":
        monkeypatch.setenv(setting, "test-aws-bearer")
    else:
        params[setting] = "https://qa.invalid" if setting == "aws_bedrock_runtime_endpoint" else "test-aws-bearer"
    with pytest.raises(BadRequestError, match="approved AWS runtime and SigV4"):
        BedrockAgentCoreA2ATransformation.get_url_and_signed_request("id", SAMPLE_PARAMS, params)


class TestGenericJsonRpcAndSessionResolution:
    """Verify generic JSON-RPC task/resubscribe methods and session header scoping."""

    def test_supports_jsonrpc_only_for_native_jsonrpc_provider(self) -> None:
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )
        from litellm.a2a_protocol.providers.langflow.config import LangFlowA2AConfig
        from litellm.a2a_protocol.providers.pydantic_ai_agents.config import (
            PydanticAIProviderConfig,
        )
        from litellm.a2a_protocol.providers.watsonx_orchestrate.config import (
            WatsonxOrchestrateA2AConfig,
        )

        assert BedrockAgentCoreA2AConfig().supports_jsonrpc() is True
        assert PydanticAIProviderConfig().supports_jsonrpc() is False
        assert LangFlowA2AConfig().supports_jsonrpc() is False
        assert WatsonxOrchestrateA2AConfig().supports_jsonrpc() is False

    def test_session_resolution_precedence_and_principal_scoping(self) -> None:
        from litellm.a2a_protocol.litellm_completion_bridge.handler import (
            A2A_RUNTIME_SESSION_ID_PARAM,
            A2A_USER_API_KEY_HASH_PARAM,
        )

        inbound_session = "inbound-runtime-session-00000000000000001"
        top_context_id = "top-level-context-id-0000000000000000002"
        configured_session = "configured-runtime-session-000000000000003"

        header_params = {
            **SAMPLE_LITELLM_PARAMS,
            A2A_USER_API_KEY_HASH_PARAM: KEY_HASH,
            A2A_RUNTIME_SESSION_ID_PARAM: inbound_session,
            "runtimeSessionId": configured_session,
        }
        assert _session_header(_params_with_context(CONTEXT_ID), header_params) == _scoped(CONTEXT_ID, KEY_HASH)
        assert _session_header({"id": "task-1"}, header_params) == _scoped(inbound_session, KEY_HASH)

        no_header_params = {
            **SAMPLE_LITELLM_PARAMS,
            A2A_USER_API_KEY_HASH_PARAM: KEY_HASH,
            "runtimeSessionId": configured_session,
        }
        assert _session_header({"contextId": top_context_id}, no_header_params) == _scoped(top_context_id, KEY_HASH)
        assert _session_header({"id": "task-1"}, no_header_params) == configured_session

    def test_invalid_inbound_runtime_session_rejected(self) -> None:
        import litellm
        from litellm.a2a_protocol.litellm_completion_bridge.handler import (
            A2A_RUNTIME_SESSION_ID_PARAM,
        )

        litellm_params = {**SAMPLE_LITELLM_PARAMS, A2A_RUNTIME_SESSION_ID_PARAM: "too-short"}
        with pytest.raises(litellm.BadRequestError, match="Invalid AgentCore runtime session id"):
            _session_header({"id": "task-1"}, litellm_params)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("method", "params"),
        [
            ("tasks/get", {"id": "task-1"}),
            ("tasks/list", {"contextId": "ctx-000000000000000000000000000000001"}),
            ("tasks/cancel", {"id": "task-1"}),
            ("agent/getAuthenticatedExtendedCard", {}),
        ],
    )
    async def test_handle_jsonrpc_signs_and_forwards_method(
        self, httpx_transport: None, method: str, params: dict
    ) -> None:
        from litellm.a2a_protocol.litellm_completion_bridge.handler import (
            A2A_RUNTIME_SESSION_ID_PARAM,
            A2A_USER_API_KEY_HASH_PARAM,
        )
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        inbound_session = "session-for-task-method-0000000000000001"
        litellm_params = {
            "model": SAMPLE_MODEL,
            "custom_llm_provider": "bedrock",
            "aws_access_key_id": "AKIAIOSFODNN7EXAMPLE",
            "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "aws_region_name": "us-west-2",
            A2A_USER_API_KEY_HASH_PARAM: KEY_HASH,
            A2A_RUNTIME_SESSION_ID_PARAM: inbound_session,
        }

        with respx.mock(assert_all_called=True) as router:
            route = router.post(url__regex=r".*/invocations.*").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": "req-99",
                        "result": {"id": "task-1", "status": {"state": "canceled"}},
                    },
                )
            )
            result = await BedrockAgentCoreA2AConfig().handle_jsonrpc(
                method=method,
                request_id="req-99",
                params=params,
                litellm_params=litellm_params,
                agent_extra_headers={"x-custom-trace": "trace-123"},
            )

        sent = route.calls.last.request
        sent_body = json.loads(sent.content)
        assert sent_body == {"jsonrpc": "2.0", "method": method, "id": "req-99", "params": params}
        assert sent.headers["Authorization"].startswith("AWS4-HMAC-SHA256 ")
        assert sent.headers[SESSION_HEADER] == _scoped(inbound_session, KEY_HASH)
        assert sent.headers["x-custom-trace"] == "trace-123"
        assert result["result"] == {"id": "task-1", "status": {"state": "canceled"}}

    @pytest.mark.asyncio
    async def test_handle_jsonrpc_relays_4xx_jsonrpc_error(self, httpx_transport: None) -> None:
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        with respx.mock(assert_all_called=True) as router:
            router.post(url__regex=r".*/invocations.*").mock(
                return_value=httpx.Response(
                    404,
                    json={"jsonrpc": "2.0", "id": "req-404", "error": {"code": -32001, "message": "Task not found"}},
                )
            )
            result = await BedrockAgentCoreA2AConfig().handle_jsonrpc(
                method="tasks/get",
                request_id="req-404",
                params={"id": "missing"},
                litellm_params=SAMPLE_LITELLM_PARAMS,
            )

        assert result["error"] == {"code": -32001, "message": "Task not found"}

    @pytest.mark.asyncio
    async def test_handle_jsonrpc_streaming_sends_tasks_resubscribe(self, httpx_transport: None) -> None:
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        sse_body = (
            'data: {"jsonrpc": "2.0", "id": "req-sub", "result": {"kind": "status-update", "final": false}}\n\n'
            'data: {"jsonrpc": "2.0", "id": "req-sub", "result": {"kind": "status-update", "final": true}}\n\n'
        )
        with respx.mock(assert_all_called=True) as router:
            route = router.post(url__regex=r".*/invocations.*").mock(
                return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse_body)
            )
            events = [
                event
                async for event in BedrockAgentCoreA2AConfig().handle_jsonrpc_streaming(
                    method="tasks/resubscribe",
                    request_id="req-sub",
                    params={"id": "task-1"},
                    litellm_params=SAMPLE_LITELLM_PARAMS,
                )
            ]

        sent_body = json.loads(route.calls.last.request.content)
        assert sent_body == {
            "jsonrpc": "2.0",
            "method": "tasks/resubscribe",
            "id": "req-sub",
            "params": {"id": "task-1"},
        }
        assert len(events) == 2
        assert events[1]["result"] == {"kind": "status-update", "final": True}

    @pytest.mark.asyncio
    async def test_handle_jsonrpc_streaming_relays_4xx_jsonrpc_error(self, httpx_transport: None) -> None:
        from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
            BedrockAgentCoreA2AConfig,
        )

        with respx.mock(assert_all_called=True) as router:
            router.post(url__regex=r".*/invocations.*").mock(
                return_value=httpx.Response(
                    404,
                    json={"jsonrpc": "2.0", "error": {"code": -32001, "message": "Task not found"}},
                )
            )
            events = [
                event
                async for event in BedrockAgentCoreA2AConfig().handle_jsonrpc_streaming(
                    method="tasks/resubscribe",
                    request_id="req-sub",
                    params={"id": "missing"},
                    litellm_params=SAMPLE_LITELLM_PARAMS,
                )
            ]

        assert events == [{"jsonrpc": "2.0", "error": {"code": -32001, "message": "Task not found"}}]
