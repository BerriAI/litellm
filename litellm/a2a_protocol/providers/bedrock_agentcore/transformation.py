"""
Transformation layer for Bedrock AgentCore A2A provider.

Constructs JSON-RPC envelopes, derives AgentCore URLs from model ARNs,
and signs requests via AmazonAgentCoreConfig (SigV4 or JWT).
"""

import hashlib
import json
from collections.abc import AsyncIterator, Mapping
from typing import Final, Protocol

from litellm._logging import verbose_logger
from litellm.a2a_protocol.litellm_completion_bridge.handler import (
    A2A_USER_API_KEY_HASH_PARAM,
)
from litellm.a2a_protocol.providers.bedrock_agentcore.caller_token import CallerTokenParams, token_headers
from litellm.a2a_protocol.utils import (
    get_session_id_from_a2a_params,
    scope_session_to_principal,
)
from litellm.exceptions import BadRequestError
from litellm.llms.bedrock.base_aws_llm import bedrock_bearer_token
from litellm.llms.bedrock.chat.agentcore.transformation import AmazonAgentCoreConfig
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines
from litellm.types.llms.bedrock import AwsAuthParams
from litellm.utils import load_credentials_from_list

RUNTIME_SESSION_ID_MIN_LENGTH: Final = 33
RUNTIME_SESSION_ID_MAX_LENGTH: Final = 256

# Reserved outbound header names that must never be sourced from per-request
# ``agent_extra_headers`` for AgentCore requests. ``agent_extra_headers`` carries
# values rewritten from the client-controlled ``x-a2a-{agent}-*`` convention, so
# allowing these would let any caller with access to the agent spoof the AWS
# request identity / SigV4 metadata by overwriting headers the proxy sets from
# trusted server-side config.
#
# The runtime headers (session / user id) are derived server-side from the A2A
# ``message.contextId`` and ``runtimeSessionId`` / ``runtimeUserId`` in the
# agent's ``litellm_params``;
# ``authorization`` is set by the AgentCore signer (JWT or SigV4); ``host`` and
# the ``x-amz-*`` family are owned by SigV4 itself.
_RESERVED_EXACT_HEADERS: Final = frozenset(
    {
        "authorization",
        "host",
    }
)
_RESERVED_PREFIX_HEADERS: Final[tuple[str, ...]] = (
    "x-amzn-bedrock-agentcore-runtime-",
    "x-amz-",
)


class KeylessAgentCoreSessionPrincipal(str):
    """A verified custom-auth principal whose context has the unprefixed length budget."""


class _SSELineSource(Protocol):
    """Minimal streaming-response surface used to read SSE lines."""

    def aiter_text(self) -> AsyncIterator[str]: ...


def _filter_reserved_headers(
    agent_extra_headers: Mapping[str, str] | None,
) -> dict[str, str] | None:
    """
    Strip reserved AWS / AgentCore headers from caller-supplied
    ``agent_extra_headers`` before they are merged into the signed request.

    Returns ``None`` if the result is empty.
    """
    if not agent_extra_headers:
        return None

    filtered: Final[dict[str, str]] = {}
    dropped: Final[list[str]] = []
    for k, v in agent_extra_headers.items():
        k_lower = k.lower()
        if k_lower in _RESERVED_EXACT_HEADERS or any(k_lower.startswith(prefix) for prefix in _RESERVED_PREFIX_HEADERS):
            dropped.append(k)
            continue
        filtered[k] = v

    if dropped:
        verbose_logger.warning(
            "BedrockAgentCore A2A: dropping reserved header(s) from "
            "agent_extra_headers (not forwarded to AgentCore): %s",
            sorted(dropped),
        )

    return filtered or None


def _calling_key_hash(litellm_params: Mapping[str, object]) -> str | None:
    principal: Final = litellm_params.get(A2A_USER_API_KEY_HASH_PARAM)
    if principal is None or isinstance(principal, str):
        return principal
    if not principal:
        return None
    raise AttributeError(f"{type(principal).__name__!r} object has no attribute 'encode'", name="encode", obj=principal)


def _request_scoped_runtime_session_id(
    params: Mapping[str, object],
    litellm_params: Mapping[str, object],
) -> str | None:
    context_id: Final = get_session_id_from_a2a_params(params)
    if not isinstance(context_id, str) or not context_id:
        return None
    principal: Final = _calling_key_hash(litellm_params)
    if isinstance(principal, KeylessAgentCoreSessionPrincipal):
        if not RUNTIME_SESSION_ID_MIN_LENGTH <= len(context_id) <= RUNTIME_SESSION_ID_MAX_LENGTH:
            return context_id
        context_hash: Final = hashlib.sha256(context_id.encode("utf-8")).hexdigest()
        return scope_session_to_principal(context_hash, principal)
    return scope_session_to_principal(context_id, principal)


def _validate_runtime_session_id(session_id: str, model: str) -> str:
    if RUNTIME_SESSION_ID_MIN_LENGTH <= len(session_id) <= RUNTIME_SESSION_ID_MAX_LENGTH:
        return session_id
    raise BadRequestError(
        message=(
            f"Invalid AgentCore runtime session id {session_id!r}: AWS requires "
            f"{RUNTIME_SESSION_ID_MIN_LENGTH}-{RUNTIME_SESSION_ID_MAX_LENGTH} characters. It is derived from the A2A "
            "message.contextId when set, otherwise from the agent's configured runtimeSessionId."
        ),
        model=model,
        llm_provider="bedrock",
    )


_AWS_ROLE_PARAMS: Final = frozenset({"aws_role_name", "aws_web_identity_token"})
_AWS_IDENTITY_PARAMS: Final = _AWS_ROLE_PARAMS | {"aws_access_key_id", "aws_secret_access_key", "aws_profile_name"}
_AWS_LOGIN_PARAMS: Final = _AWS_IDENTITY_PARAMS | {"api_key", "aws_session_token"}


def _with_named_credential(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    """The params as completion() would send them: a named credential fills what the agent leaves blank."""
    if not litellm_params.get("litellm_credential_name"):
        return litellm_params
    filled: Final = dict(litellm_params)
    load_credentials_from_list(filled)
    own: Final = frozenset(key for key in _AWS_LOGIN_PARAMS if litellm_params.get(key))
    if not own:
        return filled
    # A login is not assembled from two places. An agent that only names a role still needs the keys to assume it.
    withheld: Final = (frozenset({"api_key"}) if own <= _AWS_ROLE_PARAMS else _AWS_LOGIN_PARAMS) - own
    return {key: value for key, value in filled.items() if key not in withheld}


def _agentcore_model_name(litellm_params: Mapping[str, object]) -> str:
    model: Final = litellm_params.get("model", "")
    if isinstance(model, str):
        return model
    raise AttributeError(f"{type(model).__name__!r} object has no attribute 'startswith'", name="startswith", obj=model)


class BedrockAgentCoreA2ATransformation:
    """
    Request/response transformation for Bedrock AgentCore A2A agents.

    Reuses AmazonAgentCoreConfig for URL construction, ARN parsing,
    and request signing. No logic is duplicated.
    """

    @staticmethod
    def get_url_and_signed_request(
        request_id: str,
        params: Mapping[str, object],
        litellm_params: dict[str, object],
        method: str = "message/send",
        stream: bool = False,
        agent_extra_headers: Mapping[str, str] | None = None,
    ) -> tuple[str, dict[str, object], bytes]:
        """
        Build the AgentCore URL, construct a JSON-RPC envelope, and sign the request.

        Args:
            request_id: A2A JSON-RPC request ID
            params: A2A MessageSendParams
            litellm_params: Agent's litellm_params (model, api_key, etc.)
            method: JSON-RPC method name (default: "message/send")
            stream: Whether this is a streaming request
            agent_extra_headers: Per-request headers (from x-a2a-{agent}-* rewrite and
                admin extra_headers) to forward on the upstream HTTP call. Merged into
                the headers dict before signing so SigV4 includes them in the signature.
                Reserved AWS / AgentCore identity headers (``authorization``, ``host``,
                ``x-amzn-bedrock-agentcore-runtime-*``, ``x-amz-*``) are filtered out
                here to prevent a caller-controlled ``x-a2a-{agent}-*`` header from
                spoofing the AgentCore runtime user id or other SigV4 metadata. Use
                ``api_key`` / ``runtimeUserId`` / ``runtimeSessionId`` in litellm_params
                (not ``agent_extra_headers``) to override those values. The runtime
                session id is taken from ``params["message"]["contextId"]`` (scoped to
                the authenticated principal) when present, then ``runtimeSessionId``, else generated.

        Returns:
            Tuple of (url, signed_headers, signed_body_bytes)
        """
        resolved_params: Final = _with_named_credential(litellm_params)

        # Extract model and strip the "bedrock/" prefix
        # "bedrock/agentcore/arn:aws:..." → "agentcore/arn:aws:..."
        model: Final = _agentcore_model_name(resolved_params)
        agentcore_model: Final = model.removeprefix("bedrock/")

        # Build optional_params from litellm_params (everything except model and custom_llm_provider)
        optional_params: Final = {k: v for k, v in resolved_params.items() if k not in ("model", "custom_llm_provider")}

        configured_api_base: Final = optional_params.get("api_base")
        configured_api_key: Final = optional_params.get("api_key")
        has_aws_identity: Final = any(optional_params.get(key) for key in _AWS_IDENTITY_PARAMS)
        # "" signs with SigV4. None would let the server's AWS_BEARER_TOKEN_BEDROCK replace the agent's identity.
        signing_api_key: Final = (
            configured_api_key
            if isinstance(configured_api_key, str)
            else ""
            if configured_api_key is not None or has_aws_identity
            else None
        )

        agentcore_config: Final = AmazonAgentCoreConfig()

        # Derive URL from ARN
        url: Final = agentcore_config.get_complete_url(
            api_base=configured_api_base if isinstance(configured_api_base, str) else None,
            api_key=signing_api_key,
            model=agentcore_model,
            optional_params=optional_params,
            litellm_params=resolved_params,
            stream=stream,
        )

        # Construct JSON-RPC 2.0 envelope
        json_rpc_body: Final = {
            "jsonrpc": "2.0",
            "method": method,
            "id": request_id,
            "params": params,
        }

        # Set required AgentCore session headers (normally set by transform_request,
        # which we skip because it also builds {"prompt": "..."})
        headers: Final[dict[str, str]] = {}
        session_id: Final = _validate_runtime_session_id(
            _request_scoped_runtime_session_id(params, resolved_params)
            or agentcore_config.get_runtime_session_id(optional_params),
            model=model,
        )
        headers["X-Amzn-Bedrock-AgentCore-Runtime-Session-Id"] = session_id
        runtime_user_id: Final = agentcore_config.get_runtime_user_id(optional_params)
        if runtime_user_id:
            headers["X-Amzn-Bedrock-AgentCore-Runtime-User-Id"] = runtime_user_id

        # Merge per-request agent headers before signing so SigV4 covers them.
        # Reserved headers are stripped first to prevent client-controlled values
        # from spoofing the AgentCore runtime identity / SigV4 metadata.
        safe_extra_headers: Final = _filter_reserved_headers(agent_extra_headers)
        if safe_extra_headers:
            headers.update(safe_extra_headers)

        if isinstance(litellm_params, CallerTokenParams):
            approved_model: Final = agentcore_model == f"agentcore/{litellm_params.runtime_arn}"
            sigv4: Final = configured_api_key in (None, "") and not bedrock_bearer_token(
                signing_api_key, AwsAuthParams.model_validate(optional_params)
            )
            if not approved_model or optional_params.get("aws_bedrock_runtime_endpoint") or not sigv4:
                raise BadRequestError(
                    message="AgentCore caller-token forwarding requires the approved AWS runtime and SigV4",
                    model=model,
                    llm_provider="bedrock",
                )
            try:
                headers.update(token_headers(litellm_params.token))
            except ValueError as exc:
                raise BadRequestError(message=str(exc), model=model, llm_provider="bedrock") from None

        # Sign the request (SigV4 or JWT depending on api_key presence)
        signed_headers, signed_body = agentcore_config.sign_request(
            headers=headers,
            optional_params=optional_params,
            request_data=json_rpc_body,
            api_base=url,
            api_key=signing_api_key,
            model=agentcore_model,
            stream=stream,
        )

        # sign_request returns Optional[bytes] — ensure we have bytes
        if signed_body is None:
            signed_body = json.dumps(json_rpc_body).encode()

        return url, signed_headers, signed_body

    @staticmethod
    async def parse_sse_events(
        response: _SSELineSource, *, log_invalid_data: bool = True
    ) -> AsyncIterator[dict[str, object]]:
        """
        Parse SSE events from an httpx streaming response.

        Reads line-by-line, parses `data:` lines as JSON, and yields each parsed dict.

        Args:
            response: httpx streaming response
            log_invalid_data: Include malformed event text in debug output.

        Yields:
            Parsed JSON dicts from SSE data lines
        """
        async for line in aiter_sse_lines(response.aiter_text()):
            line = line.strip()
            if not line:
                continue

            if line.startswith("data:"):
                data_str = line[len("data:") :].strip()
                if not data_str:
                    continue
                try:
                    event = json.loads(data_str)
                    yield event
                except json.JSONDecodeError:
                    if log_invalid_data:
                        verbose_logger.debug("BedrockAgentCore A2A: Skipping non-JSON SSE line: %s", data_str[:100])
                    continue
