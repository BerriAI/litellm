"""
Handler for Bedrock AgentCore A2A-native agents.

Sends JSON-RPC envelopes directly to AgentCore endpoints, bypassing the
completion bridge that would otherwise strip the envelope.
"""

from typing import TYPE_CHECKING
from litellm._providers import providers as _shared_providers

_lazy_providers = _shared_providers.bound(globals())

import json
from collections.abc import AsyncIterator, Mapping
from typing import Final

import httpx
from pydantic import TypeAdapter

from litellm._logging import verbose_logger
from litellm.a2a_protocol.providers.bedrock_agentcore.caller_token import CallerTokenParams
from litellm.a2a_protocol.providers.bedrock_agentcore.transformation import (
    BedrockAgentCoreA2ATransformation,
)
from litellm.exceptions import Timeout
from litellm.litellm_core_utils.core_helpers import json_contains, subscript

if TYPE_CHECKING:
    from litellm.llms.bedrock.base_aws_llm import run_aws_signing
from litellm.llms.custom_httpx.http_handler import default_cached_client_timeout, get_async_httpx_client
from litellm.types.llms.custom_http import httpxSpecialProvider

_DECODED_JSON: Final = TypeAdapter(object)


def _sanitized_transport_error(error: httpx.HTTPError | Timeout) -> Exception:
    if not isinstance(error, httpx.HTTPStatusError):
        return RuntimeError(f"AgentCore invocation failed ({type(error).__name__})")
    status: Final = error.response.status_code
    request: Final = httpx.Request("POST", "https://bedrock-agentcore.amazonaws.com/")
    return httpx.HTTPStatusError(
        f"AgentCore invocation failed (HTTP {status})",
        request=request,
        response=httpx.Response(status, request=request),
    )


async def _post_to_runtime(
    url: str, headers: Mapping[str, object], body: bytes, params: Mapping[str, object], *, stream: bool
) -> httpx.Response:
    credentialed: Final = isinstance(params, CallerTokenParams)
    client: Final = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.A2AProvider,
        params={"follow_redirects": False, "timeout": default_cached_client_timeout()} if credentialed else None,
    )
    try:
        response: Final = await client.post(url, headers=headers, data=body, stream=stream)
        response.raise_for_status()
    except (httpx.HTTPError, Timeout) as error:
        if not credentialed:
            raise
        failure: Final = _sanitized_transport_error(error)
        if isinstance(error, httpx.HTTPStatusError):
            await error.response.aclose()
    else:
        return response
    # Raise outside the exception handler so callbacks cannot follow __context__ back to the signed request.
    raise failure


class BedrockAgentCoreA2AHandler:
    """
    Handler for Bedrock AgentCore A2A requests.

    Constructs JSON-RPC envelopes, signs them via AmazonAgentCoreConfig,
    and POSTs directly to the AgentCore endpoint.
    """

    @staticmethod
    async def handle_non_streaming(
        request_id: str,
        params: Mapping[str, object],
        litellm_params: dict[str, object],
        agent_extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, object]:
        """
        Handle non-streaming A2A request to AgentCore.

        Args:
            request_id: A2A JSON-RPC request ID
            params: A2A MessageSendParams containing the message
            litellm_params: Agent's litellm_params (model, api_key, etc.)
            agent_extra_headers: Per-request headers (from x-a2a-{agent}-* rewrite and
                admin extra_headers) to forward on the upstream HTTP call.

        Returns:
            A2A JSON-RPC response dict from the AgentCore agent
        """
        url, headers, body = await _lazy_providers.run_aws_signing(
            BedrockAgentCoreA2ATransformation.get_url_and_signed_request,
            request_id=request_id,
            params=params,
            litellm_params=litellm_params,
            method="message/send",
            agent_extra_headers=agent_extra_headers,
        )

        verbose_logger.info("BedrockAgentCore A2A: Sending non-streaming request to %s", url)

        response: Final = await _post_to_runtime(url, headers, body, litellm_params, stream=False)
        response_data: Final = response.json()
        decoded_response: Final = _DECODED_JSON.validate_python(response_data)

        if json_contains(decoded_response, "error"):
            verbose_logger.warning(
                "BedrockAgentCore A2A: Agent returned error: %s",
                "[redacted]" if isinstance(litellm_params, CallerTokenParams) else subscript(decoded_response, "error"),
            )

        return response_data

    @staticmethod
    async def handle_streaming(
        request_id: str,
        params: Mapping[str, object],
        litellm_params: dict[str, object],
        agent_extra_headers: Mapping[str, str] | None = None,
    ) -> AsyncIterator[dict[str, object]]:
        """
        Handle streaming A2A request to AgentCore.

        Args:
            request_id: A2A JSON-RPC request ID
            params: A2A MessageSendParams containing the message
            litellm_params: Agent's litellm_params (model, api_key, etc.)
            agent_extra_headers: Per-request headers (from x-a2a-{agent}-* rewrite and
                admin extra_headers) to forward on the upstream HTTP call.

        Yields:
            A2A streaming response events from the AgentCore agent
        """
        url, headers, body = await _lazy_providers.run_aws_signing(
            BedrockAgentCoreA2ATransformation.get_url_and_signed_request,
            request_id=request_id,
            params=params,
            litellm_params=litellm_params,
            method="message/stream",
            stream=True,
            agent_extra_headers=agent_extra_headers,
        )

        verbose_logger.info("BedrockAgentCore A2A: Sending streaming request to %s", url)

        response: Final = await _post_to_runtime(url, headers, body, litellm_params, stream=True)

        credentialed: Final = isinstance(litellm_params, CallerTokenParams)
        try:
            # Check content type — AgentCore may return JSON instead of SSE
            content_type: Final = ", ".join(response.headers.get_list("content-type")).lower()

            if "application/json" in content_type:
                # Single JSON response fallback (not SSE)
                verbose_logger.debug(
                    "BedrockAgentCore A2A streaming: received JSON instead of SSE, yielding as single event"
                )
                response_body: Final = await response.aread()
                response_data: Final = json.loads(response_body)
                yield response_data
            else:
                # SSE stream — parse data: lines
                async for event in BedrockAgentCoreA2ATransformation.parse_sse_events(
                    response, log_invalid_data=not credentialed
                ):
                    yield event
        except httpx.RequestError:
            if not credentialed:
                raise
        else:
            return
        finally:
            if credentialed:
                await response.aclose()
        raise RuntimeError("AgentCore response stream failed")


def __getattr__(name: str) -> object:
    return getattr(_lazy_providers, name)
