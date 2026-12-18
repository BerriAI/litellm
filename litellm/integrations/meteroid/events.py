"""
LiteLLM's logged call as Meteroid usage events: one per token class, with the id
``<call id>:<start>:<class>`` so a batch sent twice is billed once. Only usage metadata leaves the proxy.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import ConfigDict

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.integrations.meteroid import CustomerSource, MeteroidEvent, MeteroidSettings, TokenClass
from litellm.types.llms.base_model import LiteLLMBaseModel

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


class _Logged(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)


class _PromptTokensDetails(_Logged):
    cached_tokens: int | None = None
    cache_write_tokens: int | None = None


class _CompletionTokensDetails(_Logged):
    reasoning_tokens: int | None = None


class _Usage(_Logged):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_tokens_details: _PromptTokensDetails | None = None
    completion_tokens_details: _CompletionTokensDetails | None = None
    cache_read_input_tokens: int | None = None
    cache_creation_input_tokens: int | None = None


class _ModelParameters(_Logged):
    user: object = None


class LoggedMetadata(_Logged):
    usage_object: _Usage | None = None
    # The caller writes it: read as it comes, so a malformed one never stops the call being billed.
    requester_metadata: object = None
    user_api_key_customer_org_alias: str | None = None
    user_api_key_customer_member_id: str | None = None
    user_api_key_end_user_id: str | None = None
    user_api_key_team_id: str | None = None
    user_api_key_team_alias: str | None = None
    user_api_key_user_id: str | None = None
    user_api_key_alias: str | None = None


class LoggedCall(_Logged):
    """The fields of a ``StandardLoggingPayload`` that billing reads."""

    litellm_call_id: str | None = None
    id: str | None = None
    model: str | None = None
    model_group: str | None = None
    custom_llm_provider: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    response_cost: float | None = None
    startTime: float | None = None
    endTime: float | None = None
    end_user: object = None
    model_parameters: _ModelParameters | None = None
    metadata: LoggedMetadata = LoggedMetadata()


@dataclass(frozen=True, slots=True)
class CustomerIdentities:
    customer_org_alias: str | None
    customer_member_id: str | None
    end_user: str | None
    team_id: str | None
    team_alias: str | None
    user_id: str | None
    key_alias: str | None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _request_user(call: LoggedCall) -> str | None:
    """The request's ``user`` field: LiteLLM logs it as ``end_user`` for proxied calls only, not SDK ones."""
    user: Final = call.model_parameters.user if call.model_parameters else None
    return user if isinstance(user, str) else None


def identities_of_call(call: LoggedCall) -> CustomerIdentities:
    metadata: Final = call.metadata
    return CustomerIdentities(
        customer_org_alias=metadata.user_api_key_customer_org_alias,
        customer_member_id=metadata.user_api_key_customer_member_id,
        end_user=_text(call.end_user) or metadata.user_api_key_end_user_id or _request_user(call),
        team_id=metadata.user_api_key_team_id,
        team_alias=metadata.user_api_key_team_alias,
        user_id=metadata.user_api_key_user_id,
        key_alias=metadata.user_api_key_alias,
    )


def identities_before_call(auth: "UserAPIKeyAuth", body_user: str | None) -> CustomerIdentities:
    """What the call's log will carry, from the authenticated key alone: a request body can name anyone."""
    hierarchy: Final = auth.customer_hierarchy
    return CustomerIdentities(
        customer_org_alias=hierarchy.customer_org_alias if hierarchy else None,
        customer_member_id=hierarchy.customer_member_id if hierarchy else None,
        end_user=auth.end_user_id or body_user,
        team_id=auth.team_id,
        team_alias=auth.team_alias,
        user_id=auth.user_id,
        key_alias=auth.key_alias,
    )


def _identity(identities: CustomerIdentities, source: CustomerSource) -> str | None:
    match source:
        case "customer_org_alias":
            return identities.customer_org_alias
        case "customer_member_id":
            return identities.customer_member_id
        case "end_user":
            return identities.end_user
        case "team_id":
            return identities.team_id
        case "team_alias":
            return identities.team_alias
        case "user_id":
            return identities.user_id
        case "key_alias":
            return identities.key_alias


def customer_of(identities: CustomerIdentities, sources: Sequence[CustomerSource]) -> str | None:
    """The first identity of ``sources`` the call carries, which is the Meteroid customer's alias."""
    for source in sources:
        value = _identity(identities, source)
        if value is None or not value.strip():
            continue
        # Taken as written: trimmed, a team id "acme " would be billed to the customer "acme".
        return value if value == value.strip() else None
    return None


def _count(value: int | None) -> int:
    return max(0, value or 0)


def token_counts(call: LoggedCall) -> Mapping[TokenClass, int]:
    """LiteLLM counts cache reads and writes in prompt tokens and reasoning in completion tokens: split them out."""
    usage: Final = call.metadata.usage_object or _Usage()
    prompt: Final = _count(call.prompt_tokens or usage.prompt_tokens)
    completion: Final = _count(call.completion_tokens or usage.completion_tokens)
    prompt_details: Final = usage.prompt_tokens_details or _PromptTokensDetails()
    reasoning_reported: Final = (
        usage.completion_tokens_details.reasoning_tokens if usage.completion_tokens_details else None
    )
    cache_read: Final = min(_count(prompt_details.cached_tokens or usage.cache_read_input_tokens), prompt)
    cache_written: Final = prompt_details.cache_write_tokens or usage.cache_creation_input_tokens
    cache_write: Final = min(_count(cache_written), prompt - cache_read)
    reasoning: Final = min(_count(reasoning_reported), completion)
    return MappingProxyType(
        {
            "input": prompt - cache_read - cache_write,
            "output": completion - reasoning,
            "cache_read": cache_read,
            "cache_write": cache_write,
            "reasoning": reasoning,
        }
    )


def decimal_text(value: float | None) -> str | None:
    """A number as plain decimal text (``0.00001``, never ``1e-05``), which Meteroid's metering parses."""
    if value is None:
        return None
    try:
        number: Final = Decimal(str(value))
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    text: Final = format(number.normalize(), "f")
    return "0" if text in ("", "-0") else text


def _timestamp(end_time: float | None) -> str | None:
    if end_time is None:
        return None
    return datetime.fromtimestamp(end_time, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _call_key(request_id: str, start_time: float | None) -> str:
    # Callers can set the call id (x-litellm-call-id); the start time, set by the proxy, keeps two
    # calls sharing one from being billed as one. In microseconds, as the timestamps are.
    return request_id if start_time is None else f"{request_id}:{round(start_time * 1_000_000)}"


def _properties(
    call: LoggedCall, request_id: str, token_class: TokenClass, tokens: int, first: bool
) -> Mapping[str, str]:
    cost: Final = decimal_text(call.response_cost) if first else None
    requester: Final = as_str_mapping(call.metadata.requester_metadata)
    payer: Final[object] = requester.get("payer") if requester is not None else None
    return MappingProxyType(
        {
            "model": call.model_group or call.model or "",
            "provider": call.custom_llm_provider or "",
            "token_class": token_class,
            "request_id": request_id,
            "tokens": str(tokens),
            **({"cost_reported": cost, "cost_currency": "USD"} if cost is not None else {}),
            **({"payer": payer} if isinstance(payer, str) and payer else {}),
        }
    )


def _billed_classes(call: LoggedCall) -> Iterator[tuple[TokenClass, int]]:
    return ((token_class, tokens) for token_class, tokens in token_counts(call).items() if tokens > 0)


def events_for(call: LoggedCall, request_id: str, settings: MeteroidSettings) -> tuple[MeteroidEvent, ...]:
    """The events of one successful call, none when the call names no customer."""
    customer: Final = customer_of(identities_of_call(call), settings.customer_sources)
    if customer is None:
        return ()
    timestamp: Final = _timestamp(call.endTime)
    call_key: Final = _call_key(request_id, call.startTime)
    return tuple(
        MeteroidEvent(
            event_id=f"{call_key}:{token_class}",
            code=settings.event_code,
            customer=customer,
            properties=_properties(call, request_id, token_class, tokens, first=index == 0),
            **({"timestamp": timestamp} if timestamp else {}),
        )
        for index, (token_class, tokens) in enumerate(_billed_classes(call))
    )
