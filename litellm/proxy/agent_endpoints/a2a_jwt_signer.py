"""Admin-controlled end-user JWT verification and gateway signing seam for A2A agent calls."""

import contextlib
import itertools
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.ai_tool_identity import is_system_tag
from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
    DEFAULT_A2A_TARGET_HEADER,
    MCPJWTSigner,
    get_active_mcp_jwt_signers,
    peek_unverified_jwt_issuer,
    validate_jwt_header_name,
)
from litellm.proxy.guardrails.guardrail_initializers import configured_event_hooks
from litellm.types.agents import AgentResponse
from litellm.types.guardrails import GuardrailEventHooks, Mode

A2A_END_USER_JWT_PARAM: Final = "end_user_jwt"
_GENERIC_SIGNER_ERROR: Final = "A2A end-user JWT signing is misconfigured for this agent. Contact your administrator."
_CUSTOM_PROVIDER_UNSUPPORTED: Final = "end_user_jwt is not supported for custom_llm_provider agents."
_LITELLM_VIRTUAL_KEY_PREFIX: Final = "sk-"
_TAG_SOURCES: Final = ("metadata", "team_metadata", "project_metadata")
_OBJECT_SEQ_ADAPTER: Final = TypeAdapter(tuple[object, ...])


class A2AEndUserJWTConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    guardrail_name: str | None = None
    header_name: str | None = None
    audience: str | None = None
    ttl_seconds: int | None = Field(default=None, gt=0)
    end_user_token_header: str | None = None

    @field_validator("guardrail_name", "audience")
    @classmethod
    def _validate_optional_non_empty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped: Final = value.strip()
        if not stripped:
            raise ValueError("Field must not be empty or whitespace")
        return stripped

    @field_validator("header_name")
    @classmethod
    def _validate_target_header(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_jwt_header_name(value, allow_litellm_prefix=False)

    @field_validator("end_user_token_header")
    @classmethod
    def _validate_inbound_header(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_jwt_header_name(value, allow_litellm_prefix=False)


@dataclass(frozen=True, slots=True)
class A2AJWTInjectionResult:
    headers: Mapping[str, str]
    target_header: str
    strip_dynamic_headers: frozenset[str]


def parse_a2a_end_user_jwt_config(
    litellm_params: Mapping[str, object] | None,
) -> A2AEndUserJWTConfig | None:
    """Validate and return A2AEndUserJWTConfig when litellm_params['end_user_jwt'] is set."""
    if litellm_params is None or A2A_END_USER_JWT_PARAM not in litellm_params:
        return None
    raw_value: Final = litellm_params[A2A_END_USER_JWT_PARAM]
    if raw_value is None:
        return None
    return A2AEndUserJWTConfig.model_validate(raw_value)


def validate_a2a_jwt_header_conflicts(
    *,
    target_header: str,
    existing_headers: Mapping[str, str] | None,
    source_label: str,
    status_code: int = 500,
) -> None:
    """Fail closed if target_header collides case-insensitively with existing_headers."""
    if not existing_headers:
        return
    lowered_target: Final = target_header.lower()
    colliding: Final = next((key for key in existing_headers if key.lower() == lowered_target), None)
    if colliding is not None:
        raise HTTPException(
            status_code=status_code,
            detail=(
                f"A2A end-user JWT target header '{target_header}' conflicts with "
                f"configured {source_label} header '{colliding}'."
            ),
        )


def _signer_supports_a2a(signer: MCPJWTSigner) -> bool:
    hook: Final = signer.event_hook
    if hook is None:
        return False
    if isinstance(hook, GuardrailEventHooks):
        return hook == GuardrailEventHooks.pre_a2a_call
    if isinstance(hook, str):
        return hook == GuardrailEventHooks.pre_a2a_call.value
    if isinstance(hook, Mode):
        return GuardrailEventHooks.pre_a2a_call.value in configured_event_hooks(hook)
    return any(item in {GuardrailEventHooks.pre_a2a_call, GuardrailEventHooks.pre_a2a_call.value} for item in hook)


def _active_a2a_signers() -> tuple[MCPJWTSigner, ...]:
    return tuple(signer for signer in get_active_mcp_jwt_signers() if _signer_supports_a2a(signer))


def _string_tags_from_bucket(metadata: object) -> tuple[str, ...]:
    mapping: Final = as_str_mapping(metadata)
    if mapping is None:
        return ()
    raw_tags: Final = mapping.get("tags")
    if not isinstance(raw_tags, list):
        return ()
    try:
        items: Final = _OBJECT_SEQ_ADAPTER.validate_python(raw_tags)
    except ValidationError:
        return ()
    return tuple(tag for tag in items if isinstance(tag, str))


def _inherited_caller_tags(user_api_key_dict: UserAPIKeyAuth) -> tuple[str, ...]:
    tags: Final = itertools.chain.from_iterable(
        _string_tags_from_bucket(attribute_or_none(user_api_key_dict, source)) for source in _TAG_SOURCES
    )
    return tuple(tag for tag in dict.fromkeys(tags) if not is_system_tag(tag))


def _admin_agent_guardrails(litellm_params: Mapping[str, object] | None) -> tuple[object, ...]:
    if litellm_params is None:
        return ()
    raw: Final = litellm_params.get("guardrails")
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,) if raw.strip() else ()
    try:
        items: Final = _OBJECT_SEQ_ADAPTER.validate_python(raw)
    except ValidationError:
        return ()
    return tuple(item for item in items if isinstance(item, str) or as_str_mapping(item) is not None)


def _has_custom_llm_provider(litellm_params: Mapping[str, object] | None) -> bool:
    return litellm_params is not None and bool(litellm_params.get("custom_llm_provider"))


def _agent_label(agent: AgentResponse) -> str:
    raw_name: Final = attribute_or_none(agent, "agent_name")
    if isinstance(raw_name, str) and raw_name.strip():
        return raw_name.strip()
    return str(agent.agent_id)


def _build_admin_selection_data(
    *,
    agent: AgentResponse,
    user_api_key_dict: UserAPIKeyAuth,
) -> dict[str, object]:  # mutable-ok: policy and auth-metadata resolvers populate metadata['guardrails'] in place
    agent_label: Final = _agent_label(agent)
    metadata: Final[dict[str, object]] = {  # mutable-ok: mutated by add_guardrails_from_auth_metadata/policy_engine
        "user_api_key_metadata": as_str_mapping(attribute_or_none(user_api_key_dict, "metadata")),
        "user_api_key_team_metadata": as_str_mapping(attribute_or_none(user_api_key_dict, "team_metadata")),
        "user_api_key_team_id": user_api_key_dict.team_id,
        "tags": list(_inherited_caller_tags(user_api_key_dict)),
    }
    return {
        "model": f"a2a_agent/{agent_label}",
        "metadata": metadata,
    }


def _with_merged_agent_guardrails(
    selection_data: Mapping[str, object],
    agent_guardrails: tuple[object, ...],
) -> Mapping[str, object]:
    if not agent_guardrails:
        return selection_data
    from litellm.integrations.custom_guardrail import merged_guardrail_entries

    meta_map: Final = as_str_mapping(selection_data.get("metadata"))
    if meta_map is None:
        return selection_data
    existing_raw: Final = meta_map.get("guardrails")
    existing_seq: Final[tuple[object, ...]] = (
        tuple(_OBJECT_SEQ_ADAPTER.validate_python(existing_raw)) if isinstance(existing_raw, list) else ()
    )
    return {
        **selection_data,
        "metadata": {
            **meta_map,
            "guardrails": merged_guardrail_entries(agent_guardrails, existing_seq),
        },
    }


async def _select_matching_a2a_signer(
    candidates: Sequence[MCPJWTSigner],
    *,
    agent: AgentResponse,
    user_api_key_dict: UserAPIKeyAuth,
) -> MCPJWTSigner | None:
    if not candidates:
        return None

    from litellm.proxy.litellm_pre_call_utils import (
        add_guardrails_from_auth_metadata,
        add_guardrails_from_policy_engine,
    )

    selection_data: Final = _build_admin_selection_data(
        agent=agent,
        user_api_key_dict=user_api_key_dict,
    )
    with contextlib.suppress(HTTPException):
        add_guardrails_from_auth_metadata(user_api_key_dict, selection_data, "metadata")
    await add_guardrails_from_policy_engine(selection_data, "metadata", user_api_key_dict)
    merged_selection: Final = _with_merged_agent_guardrails(
        selection_data,
        _admin_agent_guardrails(agent.litellm_params),
    )
    return next(
        (
            candidate
            for candidate in candidates
            if candidate.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # base hook leaves data untyped
                data=merged_selection,
                event_type=GuardrailEventHooks.pre_a2a_call,
            )
        ),
        None,
    )


async def resolve_a2a_jwt_signer(
    *,
    agent: AgentResponse,
    user_api_key_dict: UserAPIKeyAuth,
    agent_jwt_config: A2AEndUserJWTConfig | None,
) -> MCPJWTSigner | None:
    """Select the active pre_a2a_call MCPJWTSigner strictly from admin-controlled configuration."""
    if agent_jwt_config is not None and not agent_jwt_config.enabled:
        return None

    a2a_signers: Final = _active_a2a_signers()
    if agent_jwt_config is not None and agent_jwt_config.guardrail_name is not None:
        named: Final = next(
            (signer for signer in a2a_signers if signer.guardrail_name == agent_jwt_config.guardrail_name),
            None,
        )
        if named is None:
            verbose_proxy_logger.error(
                "A2A agent %s requires end_user_jwt guardrail %r, which is not registered with mode pre_a2a_call",
                _agent_label(agent),
                agent_jwt_config.guardrail_name,
            )
            raise HTTPException(status_code=500, detail=_GENERIC_SIGNER_ERROR)
        return named

    matched: Final = await _select_matching_a2a_signer(
        a2a_signers,
        agent=agent,
        user_api_key_dict=user_api_key_dict,
    )
    if matched is not None:
        return matched

    if agent_jwt_config is not None and agent_jwt_config.enabled:
        if len(a2a_signers) == 1:
            return a2a_signers[0]
        verbose_proxy_logger.error(
            "A2A agent %s enables end_user_jwt but %d pre_a2a_call mcp_jwt_signer guardrails are registered "
            "(exactly one, or end_user_jwt.guardrail_name, is required)",
            _agent_label(agent),
            len(a2a_signers),
        )
        raise HTTPException(status_code=500, detail=_GENERIC_SIGNER_ERROR)

    return None


def _strip_optional_bearer(raw_value: str) -> str:
    trimmed: Final = raw_value.strip()
    if trimmed.lower().startswith("bearer "):
        return trimmed[len("bearer ") :].strip()
    return trimmed


def _is_litellm_proxy_key(token: str) -> bool:
    if token.startswith(_LITELLM_VIRTUAL_KEY_PREFIX):
        return True
    from litellm.proxy.proxy_server import master_key

    return bool(
        isinstance(master_key, str)
        and master_key
        and secrets.compare_digest(token.encode("utf-8"), master_key.encode("utf-8"))
    )


def extract_a2a_end_user_token(
    *,
    raw_headers: Mapping[str, str],
    user_api_key_dict: UserAPIKeyAuth,
    end_user_token_header: str,
    target_header: str,
    gateway_issuer: str,
) -> str | None:
    """Extract the incoming end-user token in priority order without accepting LiteLLM admission keys."""
    lowered_headers: Final = {key.lower(): value for key, value in raw_headers.items()}
    inbound_key: Final = end_user_token_header.lower()
    if inbound_key != "authorization" and inbound_key in lowered_headers:
        inbound_token: Final = _strip_optional_bearer(lowered_headers[inbound_key])
        if inbound_token:
            return inbound_token
        return None

    target_key: Final = target_header.lower()
    if target_key != "authorization" and target_key in lowered_headers:
        forwarded_candidate: Final = _strip_optional_bearer(lowered_headers[target_key])
        if forwarded_candidate.count(".") == 2 and peek_unverified_jwt_issuer(forwarded_candidate) == gateway_issuer:
            return forwarded_candidate

    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

    bearer: Final = MCPRequestHandler.guardrail_bearer_from_raw_headers(raw_headers, user_api_key_dict)
    if bearer is None:
        return None
    bearer_value: Final = bearer.get_secret_value().strip()
    if not bearer_value or _is_litellm_proxy_key(bearer_value):
        return None
    return bearer_value


def _caller_configured_audience(caller_agent: AgentResponse) -> str | None:
    try:
        caller_cfg: Final = parse_a2a_end_user_jwt_config(caller_agent.litellm_params)
    except (ValidationError, ValueError):
        return None
    return caller_cfg.audience if caller_cfg is not None else None


async def _resolve_caller_agent_audiences(
    *,
    caller_agent_id: str,
    target_agent: AgentResponse,
    raw_token: str | None,
    gateway_issuer: str,
    lookup_agent: Callable[[str], Awaitable[AgentResponse | None]],
) -> frozenset[str]:
    is_chained_token: Final = (
        raw_token is not None
        and raw_token.strip().count(".") == 2
        and peek_unverified_jwt_issuer(raw_token.strip()) == gateway_issuer
    )
    if is_chained_token and caller_agent_id == target_agent.agent_id:
        raise HTTPException(
            status_code=401,
            detail={"error": "A2A agent cannot replay a gateway-chained end-user JWT to invoke itself"},
        )

    caller_agent: Final = await lookup_agent(caller_agent_id)
    if caller_agent is None:
        return frozenset({caller_agent_id})

    candidates: Final = (
        caller_agent_id,
        caller_agent.agent_id,
        caller_agent.agent_name,
        _caller_configured_audience(caller_agent),
    )
    return frozenset(item for item in candidates if isinstance(item, str) and item)


async def resolve_a2a_jwt_injection(
    *,
    agent: AgentResponse,
    user_api_key_dict: UserAPIKeyAuth,
    raw_headers: Mapping[str, str],
    static_headers: Mapping[str, str] | None,
    lookup_agent: Callable[[str], Awaitable[AgentResponse | None]],
) -> A2AJWTInjectionResult | None:
    """Resolve A2A signer, verify incoming end-user token, and return signed outbound headers."""
    try:
        agent_jwt_config: Final = parse_a2a_end_user_jwt_config(agent.litellm_params)
    except (ValidationError, ValueError) as exc:
        verbose_proxy_logger.error(
            "Invalid end_user_jwt configuration on A2A agent %s (%s)", _agent_label(agent), type(exc).__name__
        )
        raise HTTPException(status_code=500, detail=_GENERIC_SIGNER_ERROR) from exc

    signer: Final = await resolve_a2a_jwt_signer(
        agent=agent,
        user_api_key_dict=user_api_key_dict,
        agent_jwt_config=agent_jwt_config,
    )
    if signer is None:
        return None
    if _has_custom_llm_provider(agent.litellm_params):
        raise HTTPException(status_code=400, detail=_CUSTOM_PROVIDER_UNSUPPORTED)

    target_header: Final = (
        agent_jwt_config.header_name
        if agent_jwt_config is not None and agent_jwt_config.header_name is not None
        else signer.a2a_target_header
    )
    end_user_token_header: Final = (
        agent_jwt_config.end_user_token_header
        if agent_jwt_config is not None and agent_jwt_config.end_user_token_header is not None
        else signer.end_user_token_header
    )
    target_audience: Final = (
        agent_jwt_config.audience
        if agent_jwt_config is not None and agent_jwt_config.audience is not None
        else _agent_label(agent)
    )
    ttl_seconds: Final = agent_jwt_config.ttl_seconds if agent_jwt_config is not None else None

    validate_a2a_jwt_header_conflicts(
        target_header=target_header,
        existing_headers=static_headers,
        source_label="static_headers",
    )

    raw_token: Final = extract_a2a_end_user_token(
        raw_headers=raw_headers,
        user_api_key_dict=user_api_key_dict,
        end_user_token_header=end_user_token_header,
        target_header=target_header,
        gateway_issuer=signer.issuer,
    )

    raw_caller_agent_id: Final = attribute_or_none(user_api_key_dict, "agent_id")
    caller_agent_id: Final = (
        raw_caller_agent_id if isinstance(raw_caller_agent_id, str) and raw_caller_agent_id else None
    )
    caller_audiences: Final = (
        await _resolve_caller_agent_audiences(
            caller_agent_id=caller_agent_id,
            target_agent=agent,
            raw_token=raw_token,
            gateway_issuer=signer.issuer,
            lookup_agent=lookup_agent,
        )
        if caller_agent_id is not None
        else frozenset[str]()
    )

    try:
        signed: Final = await signer.sign_a2a_request(
            user_api_key_dict=user_api_key_dict,
            raw_token=raw_token,
            target_audience=target_audience,
            target_header=target_header,
            ttl_seconds=ttl_seconds,
            caller_agent_audiences=caller_audiences,
        )
    except ValueError as exc:
        verbose_proxy_logger.error("A2A end-user JWT signing failed for agent %s: %s", _agent_label(agent), exc)
        raise HTTPException(status_code=500, detail=_GENERIC_SIGNER_ERROR) from exc
    return A2AJWTInjectionResult(
        headers=signed.headers,
        target_header=signed.target_header,
        strip_dynamic_headers=frozenset({signed.target_header.lower(), end_user_token_header.lower()}),
    )


async def is_a2a_jwt_signing_active_for_agent(
    *,
    agent: AgentResponse,
    user_api_key_dict: UserAPIKeyAuth | None,
    request_data: Mapping[str, object],
) -> bool:
    """Return True when A2A end-user JWT verification applies to this agent."""
    try:
        agent_jwt_config: Final = parse_a2a_end_user_jwt_config(agent.litellm_params)
    except (ValidationError, ValueError):
        return True

    if agent_jwt_config is not None:
        return agent_jwt_config.enabled
    if not _active_a2a_signers():
        return False

    signer: Final = await resolve_a2a_jwt_signer(
        agent=agent,
        user_api_key_dict=user_api_key_dict if user_api_key_dict is not None else UserAPIKeyAuth(),
        agent_jwt_config=None,
    )
    return signer is not None


def _registration_target_header(
    jwt_config: A2AEndUserJWTConfig | None,
    litellm_params: Mapping[str, object] | None,
) -> str | None:
    a2a_signers: Final = _active_a2a_signers()
    if jwt_config is not None:
        if not jwt_config.enabled:
            return None
        if jwt_config.header_name is not None:
            return jwt_config.header_name
        if jwt_config.guardrail_name is not None:
            named: Final = next(
                (signer for signer in a2a_signers if signer.guardrail_name == jwt_config.guardrail_name),
                None,
            )
            if named is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"litellm_params.end_user_jwt.guardrail_name '{jwt_config.guardrail_name}' "
                        "is not registered with mode 'pre_a2a_call'."
                    ),
                )
            return named.a2a_target_header
        if a2a_signers:
            return a2a_signers[0].a2a_target_header
        return DEFAULT_A2A_TARGET_HEADER

    configured_guardrails: Final = frozenset(
        item for item in _admin_agent_guardrails(litellm_params) if isinstance(item, str)
    )
    attached: Final = next(
        (
            signer
            for signer in a2a_signers
            if signer.default_on
            or (signer.guardrail_name is not None and signer.guardrail_name in configured_guardrails)
        ),
        None,
    )
    return attached.a2a_target_header if attached is not None else None


def validate_agent_registration_end_user_jwt(
    *,
    litellm_params: Mapping[str, object] | None,
    static_headers: Mapping[str, str] | None,
) -> None:
    """Validate litellm_params.end_user_jwt and static_headers collisions on admin agent CRUD."""
    try:
        jwt_config: Final = parse_a2a_end_user_jwt_config(litellm_params)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid litellm_params.end_user_jwt: {exc}",
        ) from exc

    if jwt_config is not None and jwt_config.enabled and _has_custom_llm_provider(litellm_params):
        raise HTTPException(status_code=400, detail=f"litellm_params.{_CUSTOM_PROVIDER_UNSUPPORTED}")

    target_header: Final = _registration_target_header(jwt_config, litellm_params)
    if target_header is not None:
        validate_a2a_jwt_header_conflicts(
            target_header=target_header,
            existing_headers=static_headers,
            source_label="static_headers",
            status_code=400,
        )
